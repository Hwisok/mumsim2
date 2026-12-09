"""Observed target allocation and confirmed guidance-cost components."""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from combat import Amraam, KinematicState, aircraft_kinematics, predict_terminal_time
from f16_tables import F16Tables
from scoring import guidance_weight, target_allocation_weight


def fuel_above_bingo(fighter, bingo_lb):
    remaining = fighter.fuel_remaining_lb
    return remaining > bingo_lb and not math.isclose(
        remaining, bingo_lb, rel_tol=0.0, abs_tol=1e-9,
    )


class TeamAllocator:
    def __init__(self, doctrine):
        self.doctrine = doctrine
        self.next_update = {}
        self.changed_at = {}
        self.terminal_forecasts = {}

    def guidance_config(self):
        config = self.doctrine.data["guidance_assignment"]
        if not math.isfinite(config["max_weight"]) or config["max_weight"] < 0:
            raise ValueError("Guidance max_weight must be finite and nonnegative")
        if config["enabled"] and config["method"] != "HUNGARIAN":
            raise ValueError("Unsupported guidance assignment method")
        return config

    def terminal_horizon(self, missile, track, time_s):
        cached = self.terminal_forecasts.get(id(missile))
        age = time_s - cached[1] if cached is not None else 0.0
        if (cached is None or cached[0] is not missile or age < 0 or age >= 0.5
                or np.linalg.norm(track.target_velocity_ned_mps - cached[4]) > 1.0
                or np.linalg.norm(track.target_position_ned_m - (cached[3] + age * cached[4])) > 5.0):
            horizon = predict_terminal_time(missile, track, time_s)
            self.terminal_forecasts[id(missile)] = (
                missile, time_s, horizon, track.target_position_ned_m.copy(),
                track.target_velocity_ned_mps.copy())
            return horizon
        return None if cached[2] is None else max(0.0, cached[2] - (time_s - cached[1]))

    def can_support(self, fighter, track, horizon):
        """Check the current and predicted FCR envelope until seeker acquisition."""
        if horizon is None or not fighter.alive or fighter.fuel_remaining_s <= 0:
            return False
        bingo = self.doctrine.data["simulation"]["fuel_bingo_lb"]
        fuel_needed = horizon * F16Tables.fuel_flow_lb_per_s(F16Tables.mil_throttle)
        if fighter.fuel_remaining_lb - fuel_needed <= bingo:
            return False
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        radar = fighter.radar
        relative = track.target_position_ned_m - own.position_ned_m
        velocity = track.target_velocity_ned_mps - own.velocity_ned_mps
        samples = list(np.linspace(0.0, horizon, max(2, math.ceil(horizon / 0.5) + 1)))
        velocity_squared = float(np.dot(velocity, velocity))
        if velocity_squared:
            samples.append(float(np.clip(-np.dot(relative, velocity) / velocity_squared, 0, horizon)))
        if velocity[2]:
            crossing = float(np.clip(-relative[2] / velocity[2], 0, horizon))
            samples.extend((crossing, max(0.0, crossing - 1e-4), min(horizon, crossing + 1e-4)))
        times = np.asarray(samples)
        offsets = relative + times[:, None] * velocity
        ranges = np.linalg.norm(offsets, axis=1)
        if np.any(ranges < 1e-6) or np.any(ranges > radar.detection_range_m):
            return False
        if np.any(offsets @ own.forward_ned < ranges * math.cos(radar.half_angle_rad)):
            return False
        radial = np.abs(offsets @ velocity / ranges)
        if radar.ground_clutter_radial_speed_mps is None:
            altitudes = -(own.position_ned_m[2] + own.velocity_ned_mps[2] * times)
            threshold = np.array([0.04 * F16Tables.speed_of_sound(altitude) for altitude in altitudes])
        else:
            threshold = radar.ground_clutter_radial_speed_mps
        return not np.any((offsets[:, 2] > 0) & (radial < threshold))

    def guidance_cost(self, fighter, track, group, prior_targets, horizon):
        state = fighter.decision.state if fighter.decision is not None else "CRUISE"
        if state == "CRUISE":
            state = "ATTACK"
        elif state not in ("ATTACK", "DEFENSIVE_ATTACK", "AUXILIARY"):
            state = "DEFENSIVE_ATTACK"
        return max(guidance_weight(
            track.range_m / 1000, abs(math.degrees(track.yaw_error_rad)),
            fighter.fuel_remaining_lb, state, True,
            float(np.linalg.norm(missile.position_ned_m - fighter.state[6:9])) / 1000,
            guiding=bool(prior_targets), consistent=missile.target_id in prior_targets,
            guidance_available=self.can_support(fighter, track, horizon),
        ) for missile in group)

    def launch_provider(self, launcher, track, fighters, tracks, missiles, time_s):
        """Select a free, target-tracking provider without displacing existing guidance."""
        config = self.guidance_config()
        own = aircraft_kinematics(launcher.identifier, launcher.state)
        target = KinematicState(track.target_id, track.target_position_ned_m.copy(),
                                track.target_velocity_ned_mps.copy(), np.zeros(3))
        missile = Amraam("prospective", launcher.identifier, target.identifier, own, target,
                         time_s, high_lob=launcher.launcher.high_lob_enabled)
        horizon = predict_terminal_time(missile, track, time_s)
        candidates = []
        for fighter in fighters:
            if fighter.side != launcher.side or not fighter.alive:
                continue
            if (not config["enabled"] or config["launcher_must_guide"]) and fighter is not launcher:
                continue
            assigned = [m for m in missiles
                        if getattr(m, "guidance_provider_id", None) == fighter.identifier
                        and m.active and m.mode != "terminal" and not m.seeker_locked]
            if assigned and not config["support_multiple_missiles"]:
                continue
            provider_track = next((t for t in tracks.get(fighter.identifier, [])
                                   if t.target_id == track.target_id), None)
            if provider_track is None:
                continue
            prior_targets = {m.target_id for m in assigned}
            quality = self.guidance_cost(fighter, provider_track, [missile], prior_targets, horizon)
            if quality <= config["max_weight"]:
                candidates.append((fighter.identifier != launcher.identifier,
                                   quality if config["best_sensor_priority"] else 0,
                                   fighter.identifier))
        return min(candidates)[2] if candidates else None

    def observations(self, fighter, tracks):
        estimates = dict(fighter.awacs_estimates)
        estimates.update({t.target_id: (t.target_position_ned_m, t.target_velocity_ned_mps)
                          for t in tracks.get(fighter.identifier, [])})
        return estimates

    def _assign_fallbacks(self, team, observations):
        for fighter in team:
            if not fighter.alive:
                fighter.assigned_target_id = None
                fighter.assignment_is_fallback = False
                continue
            if fighter.assigned_target_id is not None and not getattr(
                    fighter, "assignment_is_fallback", False):
                continue
            estimates = observations[fighter.identifier]
            fighter.assigned_target_id = min(
                estimates,
                key=lambda target: (
                    float(np.linalg.norm(estimates[target][0] - fighter.state[6:9])),
                    target,
                ),
                default=None,
            )
            fighter.assignment_is_fallback = fighter.assigned_target_id is not None

    def targets(self, fighters, tracks, time_s):
        config = self.doctrine.data["target_assignment"]
        for fighter in fighters:
            fighter.assignment_enabled = config["enabled"]
        if not config["enabled"]:
            for fighter in fighters:
                fighter.assigned_target_id = None
                fighter.assignment_is_fallback = False
            return
        if config["method"] != "HUNGARIAN":
            raise ValueError("Unsupported target assignment method")
        by_id = {f.identifier: f for f in fighters}
        for side in sorted({f.side for f in fighters}):
            team = sorted((f for f in fighters if f.side == side), key=lambda f: f.identifier)
            observations = {
                f.identifier: {
                    target: estimate for target, estimate in self.observations(f, tracks).items()
                    if target not in by_id or (by_id[target].alive and by_id[target].side != side)
                }
                for f in team
            }
            def eligible(fighter):
                fuel_lb = getattr(fighter, "fuel_remaining_lb", None)
                bingo_lb = self.doctrine.data.get("simulation", {}).get("fuel_bingo_lb")
                if fuel_lb is not None and bingo_lb is not None:
                    above_bingo = fuel_above_bingo(fighter, bingo_lb)
                else:
                    above_bingo = (
                        fighter.fuel_remaining_s > fighter.fuel_capacity_s *
                        self.doctrine.data["global"]["fuel_bingo_frac"]
                    )
                return fighter.alive and fighter.launcher.remaining > 0 and above_bingo
            invalid = False
            for fighter in team:
                if fighter.assigned_target_id is not None and (
                        not fighter.alive
                        or (not getattr(fighter, "assignment_is_fallback", False) and not eligible(fighter))
                        or fighter.assigned_target_id not in observations[fighter.identifier]):
                    fighter.assigned_target_id = None
                    fighter.assignment_is_fallback = False
                    invalid = True
            if not invalid and time_s + 1e-9 < self.next_update.get(side, 0):
                self._assign_fallbacks(team, observations)
                continue
            hz = config.get("reevaluate_hz", self.doctrine.data["global"]["assignment_hz"])
            self.next_update[side] = time_s + 1 / hz
            capacity = config["constraints"]["max_shooters_per_target"]
            if config["constraints"]["max_targets_per_shooter"] != 1:
                raise ValueError("The simulator supports one combat target per shooter")
            targets = sorted({t for f in team if eligible(f) for t in observations[f.identifier]})
            slots = [target for target in targets for _ in range(capacity)]
            hysteresis = config.get("hysteresis_s", self.doctrine.data["global"]["assignment_hysteresis_s"])
            free = []
            previous = {f.identifier: f.assigned_target_id for f in team}
            for fighter in team:
                old = fighter.assigned_target_id
                was_fallback = getattr(fighter, "assignment_is_fallback", False)
                if (not was_fallback and old in slots and eligible(fighter)
                        and time_s - self.changed_at.get(fighter.identifier, -math.inf) < hysteresis):
                    slots.remove(old)
                else:
                    fighter.assigned_target_id = None
                    fighter.assignment_is_fallback = False
                    if eligible(fighter):
                        free.append(fighter)
                        if was_fallback:
                            previous[fighter.identifier] = None
            if not free or not slots:
                self._assign_fallbacks(team, observations)
                continue
            # Dummy slots allow unmatched shooters without bypassing target capacity.
            costs = np.full((len(free), len(slots) + len(free)), 1e6)
            for i, fighter in enumerate(free):
                own = aircraft_kinematics(fighter.identifier, fighter.state)
                decision = getattr(fighter, "decision", None)
                state = getattr(decision, "state", None)
                fuel_lb = getattr(fighter, "fuel_remaining_lb", None)
                for j, target in enumerate(slots):
                    estimate = observations[fighter.identifier].get(target)
                    if estimate is None:
                        continue
                    delta = estimate[0] - own.position_ned_m
                    distance = float(np.linalg.norm(delta))
                    los = delta / max(distance, 1e-9)
                    heading_cosine = float(np.clip(np.dot(own.forward_ned, los), -1, 1))
                    yawangle_degree = math.degrees(math.acos(heading_cosine))
                    detected = any(
                        track.target_id == target
                        for track in tracks.get(fighter.identifier, [])
                    )
                    costs[i, j] = target_allocation_weight(
                        distance / 1000,
                        yawangle_degree,
                        fuel_lb,
                        state,
                        detected,
                        target,
                        previous[fighter.identifier],
                    )
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if j < len(slots) and costs[i, j] < 1e6:
                    fighter = free[i]
                    fighter.assigned_target_id = slots[j]
                    if previous[fighter.identifier] != slots[j]:
                        self.changed_at[fighter.identifier] = time_s
            self._assign_fallbacks(team, observations)

    def guidance(self, fighters, tracks, missiles, time_s=0.0):
        config = self.guidance_config()
        threshold = config["max_weight"]
        by_id = {f.identifier: f for f in fighters}
        active_ids = {id(m) for m in missiles if m.active}
        self.terminal_forecasts = {key: value for key, value in self.terminal_forecasts.items()
                                   if key in active_ids}
        previous_targets = {f.identifier: set() for f in fighters}
        for missile in missiles:
            provider_id = getattr(missile, "guidance_provider_id", None)
            provider = by_id.get(provider_id)
            if (provider is not None and provider.alive and provider.fuel_remaining_s > 0
                    and missile.active and missile.mode != "terminal" and not missile.seeker_locked
                    and any(t.target_id == missile.target_id for t in tracks.get(provider_id, []))):
                previous_targets[provider_id].add(missile.target_id)
        for fighter in fighters:
            fighter.guidance_missile_ids = ()
            fighter.guidance_target_id = None
        groups = {}
        for missile in sorted(missiles, key=lambda m: m.identifier):
            if not missile.active or missile.mode == "terminal" or missile.seeker_locked:
                missile.guidance_provider_id = None
                continue
            key = ((missile.launcher_id, missile.target_id) if
                   not config["enabled"] or config["launcher_must_guide"] else
                   (by_id[missile.launcher_id].side, missile.launcher_id, missile.target_id))
            if not config["support_multiple_missiles"]:
                key += (missile.identifier,)
            if not config["handover_enabled"]:
                prior = getattr(missile, "guidance_reserved_provider_id", None)
                if prior is None:
                    prior = getattr(missile, "guidance_provider_id", None)
                    missile.guidance_reserved_provider_id = prior
                key += (prior,)
            else:
                missile.guidance_reserved_provider_id = None
            groups.setdefault(key, []).append(missile)
        groups = list(groups.values())
        if not groups:
            return
        capacity = len(groups) if config["support_multiple_missiles"] else 1
        providers = [identifier for identifier in sorted(by_id) for _ in range(capacity)]
        costs = np.full((len(groups), len(providers) + len(groups)), 1e6)
        available_by_group = []
        reserved = set()
        fixed = {}
        for i, group in enumerate(groups):
            first = group[0]
            launcher = by_id[first.launcher_id]
            candidates = []
            prediction_track = next((t for fighter in fighters if fighter.side == launcher.side
                                     for t in tracks.get(fighter.identifier, [])
                                     if t.target_id == first.target_id), None)
            horizons = ([self.terminal_horizon(missile, prediction_track, time_s)
                         for missile in group] if prediction_track is not None else [])
            horizon = max(horizons) if horizons and all(h is not None for h in horizons) else None
            for fighter in fighters:
                if not fighter.alive or fighter.side != launcher.side or fighter.fuel_remaining_s <= 0:
                    continue
                if (not config["enabled"] or config["launcher_must_guide"]) and any(
                        m.launcher_id != fighter.identifier for m in group):
                    continue
                track = next((t for t in tracks.get(fighter.identifier, []) if t.target_id == first.target_id), None)
                if track is not None:
                    prior_targets = previous_targets[fighter.identifier]
                    quality = self.guidance_cost(fighter, track, group, prior_targets, horizon)
                    if quality <= threshold:
                        candidates.append((quality if config["best_sensor_priority"] else 0, fighter.identifier))
            available = {identifier for _, identifier in candidates}
            prior = getattr(first, "guidance_reserved_provider_id", None)
            available_by_group.append(available)
            if not config["handover_enabled"] and prior is not None:
                if prior not in available:
                    fixed[i] = None
                elif not config["support_multiple_missiles"] and prior in reserved:
                    # Keep the original provider reservation, but suspend excess
                    # tasks rather than hand them over or violate single capacity.
                    fixed[i] = None
                else:
                    fixed[i] = prior
                    reserved.add(prior)
            for quality, identifier in candidates:
                for j, provider_id in enumerate(providers):
                    if provider_id == identifier:
                        costs[i, j] = (
                            quality - threshold - 1
                            if config["support_multiple_missiles"]
                            and identifier == first.launcher_id else quality
                        )
        if config["handover_enabled"] and not config["support_multiple_missiles"]:
            occupied = {
                getattr(group[0], "guidance_provider_id", None)
                for i, group in enumerate(groups)
                if getattr(group[0], "guidance_provider_id", None) in available_by_group[i]
            }
            # Do not displace another missile's existing provider.
            for i, group in enumerate(groups):
                launcher_id = group[0].launcher_id
                prior = getattr(group[0], "guidance_provider_id", None)
                if (launcher_id in available_by_group[i] and launcher_id not in reserved
                        and (prior == launcher_id or launcher_id not in occupied)):
                    fixed[i] = launcher_id
                    reserved.add(launcher_id)
            for i, group in enumerate(groups):
                if i in fixed:
                    continue
                prior = getattr(group[0], "guidance_provider_id", None)
                if prior in available_by_group[i] and prior not in reserved:
                    fixed[i] = prior
                    reserved.add(prior)
            for i, group in enumerate(groups):
                if i in fixed:
                    continue
                launcher_id = group[0].launcher_id
                if launcher_id in available_by_group[i] and launcher_id not in reserved:
                    fixed[i] = launcher_id
                    reserved.add(launcher_id)
        if not config["support_multiple_missiles"]:
            for identifier in reserved:
                if identifier in providers:
                    costs[:, providers.index(identifier)] = 1e6
        for i in fixed:
            costs[i, :] = 1e6
        rows, cols = linear_sum_assignment(costs)
        selected = dict(fixed)
        for i, j in zip(rows, cols):
            if j < len(providers) and costs[i, j] < 1e6:
                selected[i] = providers[j]
        for i, group in enumerate(groups):
            provider = selected.get(i)
            for missile in group:
                missile.guidance_provider_id = provider
                if not config["handover_enabled"] and provider is not None:
                    missile.guidance_reserved_provider_id = provider
                if provider in available_by_group[i]:
                    by_id[provider].guidance_missile_ids += (missile.identifier,)
        missile_targets = {m.identifier: m.target_id for m in missiles}
        for fighter in fighters:
            targets = {missile_targets[identifier] for identifier in fighter.guidance_missile_ids}
            selected = min((t for t in tracks.get(fighter.identifier, []) if t.target_id in targets),
                           key=lambda t: (t.range_m, t.target_id), default=None)
            fighter.guidance_target_id = selected.target_id if selected is not None else None
