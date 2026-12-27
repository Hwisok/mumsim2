"""SECA interpretation after allocation and actual payload execution."""

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import yaml

from combat import (
    AmraamLauncher, RadarTrack, aircraft_kinematics, evaluate_launch_condition,
    predict_intercept,
)
from allocation import TeamAllocator, fuel_above_bingo
from control import missile_warning_contacts
from f16_tables import F16Tables
from geometry import choose_turn, engagement_angles


EVENT_CODE_NAMES = {
    "e0": "FCR_ILLUMINATES_ENEMY",
    "e1": "ILLUMINATED_BY_ENEMY",
    "e2": "LOCKED_BY_ENEMY",
    "e3": "ATTACKED_BY_SR_MISSILE",
    "e4": "ATTACKED_BY_MR_MISSILE",
    "e5": "MR_MISSILE_IN_MIDCOURSE_GUIDANCE",
    "e6": "MR_MISSILE_IN_TERMINAL_GUIDANCE",
    "e7": "DISTANCE_TO_ENEMY_LT_Dm",
    "e8": "DISTANCE_TO_ENEMY_LT_Df",
    "e9": "ENEMY_DESTROYED",
    "e10": "F_POLE_ENDING",
}

ACTION_CODE_NAMES = {
    "a0": "TRACK_ENEMY",
    "a1": "U_TURN",
    "a2": "F_POLE",
    "a3": "TURN_90",
}


def event_expression_matches(expression, events):
    """Evaluate simple SECA event expressions containing and/or/not."""
    if expression is None:
        return True
    if not isinstance(expression, str):
        return False
    text = expression.strip()
    if not text:
        return True
    lowered = text.lower()
    if lowered in ("any", "*"):
        return True
    if lowered in ("none", "not any"):
        return not events

    active = set(events)
    active.update(EVENT_CODE_NAMES.get(code, code) for code in (
        code for code in EVENT_CODE_NAMES if code in active))
    active.update(EVENT_CODE_NAMES[code] for code in (
        code for code in EVENT_CODE_NAMES if EVENT_CODE_NAMES[code] in active))

    def replace_token(match):
        token = match.group(0)
        key = token.lower()
        if key in ("and", "or", "not"):
            return key
        name = EVENT_CODE_NAMES.get(key, token)
        return "1" if name in active or key in active or token in active else "0"

    import re
    if not re.fullmatch(r"[\w\s()]+", text.replace(".", "_")):
        return False
    boolean_text = re.sub(r"[A-Za-z_][A-Za-z0-9_.]*|\d+", replace_token, text)
    if not boolean_text.strip():
        return False
    try:
        return bool(eval(boolean_text, {"__builtins__": {}}, {}))
    except (SyntaxError, NameError):
        return False


def matches(expression, events, conditions):
    """Evaluate the doctrine's recursive boolean expression vocabulary."""
    if not expression:
        return True
    if isinstance(expression, str):
        return event_expression_matches(expression, events)
    tests = []
    for key, value in expression.items():
        if key in ("all", "any"):
            results = [matches(child, events, conditions) for child in value]
            tests.append(all(results) if key == "all" else any(results))
        elif key in ("event", "not_event", "condition", "not_condition"):
            collection = events if "event" in key else conditions
            tests.append((value in collection) != key.startswith("not_"))
        else:
            raise ValueError(f"Unknown doctrine predicate: {key}")
    return all(tests)


def specificity(expression):
    if isinstance(expression, str):
        return 2 if expression.lower() not in ("any", "none") else 1
    return sum(
        sum(specificity(child) for child in value) if key in ("all", "any") else 1
        for key, value in (expression or {}).items()
    )


def action_list(spec, choose=None):
    if not spec:
        return []
    if isinstance(spec, str):
        if spec.upper() in ("NONE", "NOTHING"):
            return []
        if spec.lower() in ACTION_CODE_NAMES:
            spec = ACTION_CODE_NAMES[spec.lower()]
        return [spec]
    if isinstance(spec, list):
        return [action for child in spec for action in action_list(child, choose)]
    if "choose_one" in spec:
        options = spec["choose_one"]
        return action_list(choose(options) if choose else options[0], choose)
    if "action" in spec:
        return action_list(spec["action"], choose)
    raise ValueError(f"Unknown doctrine action: {spec}")


class Doctrine:
    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).with_name("seca_doctrine.yaml")
        with path.open(encoding="utf-8") as source:
            self.data = yaml.safe_load(source)
        self._normalize_legacy_sections()
        self.state_code_names = {
            str(value["code"]).lower(): name
            for name, value in self.data["states"].items()
        }
        self.event_code_names = {
            str(value["code"]).lower(): name
            for name, value in self.data["events"].items()
        }
        self.action_code_names = {
            str(value["code"]).lower(): name
            for name, value in self.data["actions"].items()
        }
        self.rules = self.data["rules"]
        for rule in self.rules:
            state = rule.get("state")
            if isinstance(state, str) and state.lower() in self.state_code_names:
                rule["state"] = self.state_code_names[state.lower()]
            elif isinstance(state, list):
                rule["state"] = [
                    self.state_code_names.get(item.lower(), item) for item in state
                ]
            next_state = rule.get("next_state")
            if isinstance(next_state, str):
                rule["next_state"] = self.state_code_names.get(
                    next_state.lower(), next_state)
            action = rule.get("action")
            if isinstance(action, str):
                rule["action"] = self.action_code_names.get(action.lower(), action)
        self.defaults = self.data["simulator_defaults"]
        self.period_s = 1.0 / self.data.get("global", {}).get("decision_hz", 2.0)

    def _normalize_legacy_sections(self):
        """Fill simulator-only defaults and normalize supplied unit fields."""
        simulation = self.data.setdefault("simulation", {})
        nm_to_m = 1852.0
        ft_to_m = 0.3048
        if "battlefield_length_m" not in simulation:
            simulation["battlefield_length_m"] = (
                float(simulation.get("battlefield_length_NM", 50)) * nm_to_m)
        if "battlefield_width_m" not in simulation:
            simulation["battlefield_width_m"] = (
                float(simulation.get("battlefield_width_NM", 50)) * nm_to_m)
        if "ground_collision_altitude_m" not in simulation:
            simulation["ground_collision_altitude_m"] = (
                float(simulation.get("ground_collision_altitude_ft", 50)) * ft_to_m)
        if "aircraft_collision_distance_m" not in simulation:
            simulation["aircraft_collision_distance_m"] = (
                float(simulation.get("aircraft_collision_distance_ft", 50)) * ft_to_m)
        initial_state = str(simulation.get("initial_state", "s0")).lower()
        initial_name = next(
            (name for name, value in self.data["states"].items()
             if str(value["code"]).lower() == initial_state),
            "CRUISE",
        )
        simulation.setdefault("blue_initial_state", initial_name)
        simulation.setdefault("red_initial_state", initial_name)
        simulation.setdefault("blue_roles", ["MAV"])
        simulation.setdefault("red_roles", ["MAV"])
        simulation.setdefault("red_base_arrival_radius_m", 10000.0)
        simulation.setdefault("awacs_position_sigma_m", 200.0)
        simulation.setdefault("awacs_velocity_sigma_mach", 0.04)
        simulation.setdefault("awacs_hz", 0.2)
        simulation.setdefault("awacs_detection_range_m", {
            "Blue": float(simulation["battlefield_length_m"]),
            "Red": float(simulation["battlefield_length_m"]),
        })

        defaults = {
            "attack_phase_boundary_m": 45000,
            "defensive_phase_boundaries_m": [55000, 50000, 45000],
            "minimum_distance_m": {"MAV": 25000, "UAV": 20000},
            "minimum_altitude_m": 500,
            "maximum_altitude_m": 20000,
            "minimum_speed_mach": 0.25,
            "minimum_speed_mps": 0,
            "maximum_speed_mps": 450,
            "rwr_quiet_interval_s": 90,
            "post_threat_safety_s": 10,
            "evade_failure_duration_s": 15,
            "posture_aspect_boundary_deg": 90,
            "defensive_antenna_train_limit_deg": 60,
            "missile_aspect_limit_deg": 145,
            "altitude_step_m": 1000,
            "speed_step_mps": 50,
            "circle_heading_step_deg": 30,
            "emergency_offset_deg": 90,
            "missile_break_deg": 90,
            "turn_prediction_s": 5,
        }
        supplied = self.data.get("simulator_defaults", {})
        defaults.update(supplied)
        self.data["simulator_defaults"] = defaults

        self.data.setdefault("target_assignment", {
            "enabled": True,
            "method": "HUNGARIAN",
            "reevaluate_hz": 0.2,
            "hysteresis_s": 10,
            "constraints": {
                "max_targets_per_shooter": 1,
                "max_shooters_per_target": 1,
            },
        })
        self.data.setdefault("guidance_assignment", {
            "max_weight": 2.5,
            "enabled": False,
            "method": "HUNGARIAN",
            "handover_enabled": True,
            "launcher_must_guide": False,
            "best_sensor_priority": True,
            "support_multiple_missiles": False,
        })
        self.data.setdefault("launch_decision", {
            "model": "VALUE_DISTANCE",
            "launch_threshold": 0.65,
            "salvo_threshold": 0.85,
            "prohibit_duplicate_engagement": True,
            "automatic": False,
            "side_policies": {
                "Blue": {"allowed_states": ["FAST_APPROACH", "OFFENSE"]},
                "Red": {"allowed_states": ["FAST_APPROACH", "OFFENSE"]},
            },
        })
        global_config = self.data.setdefault("global", {})
        global_config.setdefault("decision_hz", 2)
        global_config.setdefault("assignment_hz", 0.2)
        global_config.setdefault("assignment_hysteresis_s", 10)
        global_config.setdefault("fuel_bingo_frac",
                                  simulation["fuel_bingo_lb"] /
                                  simulation["initial_fuel_lb"])

    def matching_rules(self, state, role, events, conditions, side=None):
        state_aliases = {
            "ATTACK": "FAST_APPROACH",
            "DEFENSIVE_ATTACK": "OFFENSE",
            "AUXILIARY": "SEARCH",
            "PROTECT": "CRUISE",
        }
        state = state_aliases.get(state, state)
        candidates = []
        for rule in self.rules:
            allowed_side = rule.get("side")
            if allowed_side and side not in (
                    [allowed_side] if isinstance(allowed_side, str) else allowed_side):
                continue
            states = rule["state"]
            if states != "ANY" and state not in ([states] if isinstance(states, str) else states):
                continue
            allowed_role = rule.get("role")
            for group_role, bounds in self.data.get("role_rule_groups", {}).items():
                if bounds["first"] <= rule["id"] <= bounds["last"]:
                    allowed_role = group_role
            if allowed_role and allowed_role not in role.upper():
                continue
            expression = rule.get("when")
            if expression is None:
                expression = rule.get("event")
            if matches(expression, events, conditions):
                candidates.append((allowed_role is not None, -specificity(expression), rule))
        return [rule for _, _, rule in sorted(candidates, key=lambda item: item[:2])]

    def select_rule(self, state, role, events, conditions, side=None):
        candidates = self.matching_rules(state, role, events, conditions, side)
        return candidates[0] if candidates else None


@dataclass(frozen=True)
class Decision:
    state: str
    actions: tuple
    rule_id: str | None
    track: object
    assessment: object
    events: frozenset
    conditions: frozenset
    previous_state: str = "CRUISE"
    previous_actions: tuple = ()
    matched_rule_ids: tuple = ()
    execution_plan: tuple = ()
    launched_missile_id: str | None = None
    assigned_target_id: str | None = None
    guidance_missile_ids: tuple = ()
    assessment_target_id: str | None = None
    engagement_angles_deg: tuple = ()
    turn_scores: tuple = ()
    assessment_range_m: float | None = None
    intercept_predicted: bool | None = None
    guidance_target_id: str | None = None
    launch_guidance_provider_id: str | None = None

    @property
    def fired(self):
        return self.launched_missile_id is not None


def aspect_deg(a, b):
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-9:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / denominator, -1, 1))))


def range_phase(distance, state, role, defaults):
    minimum = defaults["minimum_distance_m"]["UAV" if "UAV" in role.upper() else "MAV"]
    if state == "DEFENSIVE_ATTACK":
        first, second, third = defaults["defensive_phase_boundaries_m"]
        if distance > first:
            return "BEYOND_PHASE_1"
        if distance > second:
            return "PHASE_1_2"
        if distance > third:
            return "PHASE_2_3"
    elif distance > defaults["attack_phase_boundary_m"]:
        return "BEYOND_PHASE_1"
    return "PHASE_3_4" if distance >= minimum else "MINIMUM_DISTANCE"


def range_events(distance_m):
    events = set()
    if distance_m < AmraamLauncher.launch_range_m:
        events.add("DISTANCE_TO_ENEMY_LT_Dm")
    if distance_m < 45000:
        events.add("DISTANCE_TO_ENEMY_LT_Df")
    return events


class FighterDecision:
    def __init__(self, doctrine=None, initial_state="CRUISE"):
        self.doctrine = doctrine or Doctrine()
        state_aliases = {
            "ATTACK": "FAST_APPROACH",
            "DEFENSIVE_ATTACK": "OFFENSE",
            "AUXILIARY": "SEARCH",
            "PROTECT": "CRUISE",
        }
        initial_state = state_aliases.get(initial_state, initial_state)
        if initial_state not in self.doctrine.data["states"]:
            raise ValueError(f"Unknown initial doctrine state: {initial_state}")
        self.state = initial_state
        self.next_update_s = 0.0
        self.last_rwr_warning_s = None
        self.long_rwr_event_time_s = None
        self.last_threat_s = None
        self.terminal_since_s = None
        self.safety_assessment_complete = False
        self.evade_maneuver_action = None
        self.evade_maneuver_started_s = None
        self.evade_failure_emitted = False
        self.last_decision = None
        self.previous_actions = ("FLY_STRAIGHT",)

    def combat_track(self, fighter, tracks):
        if getattr(fighter, "assignment_enabled", False):
            return next((t for t in tracks if t.target_id == fighter.assigned_target_id), None)
        return min(tracks, key=lambda item: (item.range_m, item.target_id), default=None)

    def safety_events(self, fighter):
        defaults = self.doctrine.defaults
        altitude = -fighter.state[8]
        speed = float(np.linalg.norm(fighter.state[:3]))
        events = set()
        if altitude < defaults["minimum_altitude_m"]:
            events.add("ALTITUDE_TOO_LOW")
        if altitude > defaults["maximum_altitude_m"]:
            events.add("ALTITUDE_TOO_HIGH")
        if speed < defaults["minimum_speed_mach"] * F16Tables.speed_of_sound(altitude):
            events.add("SPEED_TOO_LOW")
        if not fuel_above_bingo(fighter, self.doctrine.data["simulation"]["fuel_bingo_lb"]):
            events.add("FUEL_TOO_LOW")
        return events

    def observe(self, fighter, tracks, missiles, time_s):
        defaults = self.doctrine.defaults
        observation = getattr(fighter, "observation", None)
        own = observation.own if observation is not None else aircraft_kinematics(
            fighter.identifier, fighter.state)
        observed_enemies = observation.sef if observation is not None else ()
        enemy_estimates = (
            {enemy.identifier: (enemy.position_ned_m, enemy.velocity_ned_mps)
             for enemy in observed_enemies}
            if observation is not None else fighter.awacs_estimates
        )
        warnings = missile_warning_contacts(fighter)
        rwr_lock_alert = (observation.rwr_lock_alert if observation is not None
                          else fighter.rwr.lock_alert)
        guidance_id = getattr(fighter, "guidance_target_id", None)
        track = next((t for t in tracks if t.target_id == guidance_id), None)
        if track is None:
            track = self.combat_track(fighter, tracks)
        guidance = (
            {missile.identifier for missile in observation.sfm
             if missile.guidance_aircraft_id == fighter.identifier}
            if observation is not None else set(getattr(fighter, "guidance_missile_ids", ()))
        )
        selected_id = getattr(fighter, "assigned_target_id", None)
        if selected_id is None:
            selected_id = getattr(fighter, "guidance_target_id", None)
        if track is None and selected_id is not None:
            track = next((t for t in tracks if t.target_id == selected_id), None)
        if track is None and selected_id is None and guidance:
            target_ids = {m.target_id for m in missiles if m.identifier in guidance}
            track = min((t for t in tracks if t.target_id in target_ids),
                        key=lambda t: (t.range_m, t.target_id), default=None)
        if track is None:
            if selected_id is None and not getattr(fighter, "assignment_enabled", False):
                selected_id = min(enemy_estimates,
                                  key=lambda identifier: (
                                      float(np.linalg.norm(enemy_estimates[identifier][0] -
                                                           own.position_ned_m)), identifier),
                                  default=None)
            if selected_id in enemy_estimates:
                position, velocity = enemy_estimates[selected_id]
                delta = position - own.position_ned_m
                distance = float(np.linalg.norm(delta))
                los = delta / max(distance, 1e-9)
                body_los = own.body_to_ned.T @ los
                # Rule/maneuver geometry only. Fire assessment always uses the
                # separate combat_track() result from actual FCR tracks.
                track = RadarTrack(
                    selected_id, distance, los, position, velocity,
                    math.atan2(-body_los[2], math.hypot(body_los[0], body_los[1])),
                    math.atan2(body_los[1], body_los[0]))
        events, conditions = set(), set()
        if (fighter.awacs_estimates or
                any("awacs" in enemy.source for enemy in observed_enemies)):
            events.add("AWACS_DETECTS_ENEMY")
        if tracks or any("fcr" in enemy.source for enemy in observed_enemies):
            events.add("FCR_DETECTS_ENEMY")
            events.add("FCR_ILLUMINATES_ENEMY")
        if fighter.enemy_elimination_confirmed:
            events.add("ALL_ENEMIES_DESTROYED")
            events.add("ENEMY_DESTROYED")
        if rwr_lock_alert:
            events.add("RWR_LOCK_WARNING")
            events.add("LOCKED_BY_ENEMY")
            events.add("ILLUMINATED_BY_ENEMY")
            self.last_rwr_warning_s = time_s
            self.long_rwr_event_time_s = None
        elif self.last_rwr_warning_s is not None:
            if (self.long_rwr_event_time_s is None
                    and time_s - self.last_rwr_warning_s >= defaults["rwr_quiet_interval_s"]):
                self.long_rwr_event_time_s = time_s
            if self.long_rwr_event_time_s == time_s:
                events.add("LONG_RWR_WARNING")
        terminal = bool(observation.sem) if observation is not None else bool(fighter.mws.alerts)
        if terminal:
            events.add("ENEMY_MISSILE_TERMINAL")
            events.add("MR_MISSILE_IN_TERMINAL_GUIDANCE")
            self.last_threat_s = time_s
            self.safety_assessment_complete = False
            if self.terminal_since_s is None:
                self.terminal_since_s = time_s
            threat_duration = time_s - self.terminal_since_s
            if threat_duration >= defaults["post_threat_safety_s"]:
                conditions.add("SAFETY_TIME_ACTIVE")
        elif self.last_threat_s is not None:
            self.terminal_since_s = None
            if time_s - self.last_threat_s < defaults["post_threat_safety_s"]:
                conditions.add("SAFETY_TIME_ACTIVE")
            elif not self.safety_assessment_complete:
                events.update(("SAFETY_ASSESSMENT_COMPLETE", "EVADE_SUCCESS"))
                self.safety_assessment_complete = True
        if warnings:
            nearest_range = min(warnings, key=lambda item: item[1])[1]
            if nearest_range < 25000:
                events.add("ATTACKED_BY_SR_MISSILE")
            else:
                events.add("ATTACKED_BY_MR_MISSILE")
                events.add("MR_MISSILE_IN_MIDCOURSE_GUIDANCE")
        if (self.evade_maneuver_started_s is not None
                and not self.evade_failure_emitted
                and time_s - self.evade_maneuver_started_s
                >= defaults["evade_failure_duration_s"]):
            events.add("EVADE_FAILURE")
            self.evade_failure_emitted = True
        if guidance:
            events.add("GUIDANCE_TASK_ASSIGNED")
        altitude = -fighter.state[8]
        events.update(self.safety_events(fighter))
        if fighter.launcher.remaining > 0 and fighter.fuel_remaining_s > 0:
            conditions.add("MISSILES_AVAILABLE")
        if altitude > defaults["minimum_altitude_m"] + defaults["altitude_step_m"]:
            conditions.add("ALTITUDE_REDUCTION_ALLOWED")
        if fighter.fuel_remaining_s > 0 and (track or enemy_estimates):
            conditions.add("AUXILIARY_CONDITION")
        defensive_contacts = []
        posture_contacts = {
            enemy.identifier: (enemy.position_ned_m, enemy.velocity_ned_mps)
            for enemy in observed_enemies
        }
        if observation is None:
            posture_contacts.update(fighter.awacs_estimates)
        for observed_track in tracks:
            posture_contacts[observed_track.target_id] = (
                observed_track.target_position_ned_m,
                observed_track.target_velocity_ned_mps,
            )
        for identifier, (position, velocity) in posture_contacts.items():
            relative_position = position - own.position_ned_m
            if np.linalg.norm(velocity) < 1e-9 or np.linalg.norm(relative_position) < 1e-9:
                continue
            antenna_train = aspect_deg(velocity, -relative_position)
            limit = defaults["defensive_antenna_train_limit_deg"]
            if antenna_train < limit and not math.isclose(
                    antenna_train, limit, rel_tol=0.0, abs_tol=1e-10):
                defensive_contacts.append((
                    antenna_train, float(np.linalg.norm(relative_position)), identifier,
                ))
        fighter.maneuver_target_id = (
            min(defensive_contacts)[2]
            if defensive_contacts else None
        )
        if track:
            distance = track.range_m
            conditions.add(range_phase(distance, self.state, fighter.role, defaults))
            events.update(range_events(distance))
        assigned_id = getattr(fighter, "assigned_target_id", None)
        if assigned_id is not None:
            posture_target = posture_contacts.get(assigned_id)
        elif not getattr(fighter, "assignment_enabled", False) and track:
            posture_target = (track.target_position_ned_m, track.target_velocity_ned_mps)
        else:
            posture_target = None
        if posture_target is not None:
            position, velocity = posture_target
            relative_position = position - own.position_ned_m
            if np.linalg.norm(velocity) >= 1e-9 and np.linalg.norm(relative_position) >= 1e-9:
                track_aspect = aspect_deg(velocity, relative_position)
                boundary = defaults["posture_aspect_boundary_deg"]
                if track_aspect < boundary and not math.isclose(
                        track_aspect, boundary, rel_tol=0.0, abs_tol=1e-10):
                    conditions.add("OFFENSIVE_POSTURE")
                else:
                    conditions.add("TAIL_CHASE")
        if defensive_contacts or rwr_lock_alert:
            conditions.add("DEFENSIVE_POSTURE")
        if terminal:
            warning = min(warnings, key=lambda item: item[1])
            if aspect_deg(own.forward_ned, warning[4]) < defaults["missile_aspect_limit_deg"]:
                conditions.add("MISSILE_ASPECT_LT_145")
        return track, events, conditions

    def update(self, fighter, tracks, missiles, time_s, on_launch=None, guidance_provider=None):
        if time_s + 1e-9 < self.next_update_s:
            return None
        self.next_update_s = time_s + self.doctrine.period_s
        previous_state, previous_actions = self.state, self.previous_actions
        combat_track = self.combat_track(fighter, tracks)
        assessment_target_id = combat_track.target_id if combat_track is not None else None
        assessment_range_m = combat_track.range_m if combat_track is not None else None
        tracking = sum(m.active and combat_track is not None and m.target_id == combat_track.target_id
                       and getattr(m, "launcher_side", fighter.side) == fighter.side for m in missiles)
        observation = getattr(fighter, "observation", None)
        observed_threat = (
            observation.rwr_lock_alert or observation.sem
            if observation is not None else fighter.rwr.lock_alert or fighter.mws.alerts
        )
        under_threat = bool(observed_threat or self.safety_events(fighter))
        assessment = evaluate_launch_condition(
            combat_track, fighter.launcher.remaining, tracking,
            under_threat,
            tactical=False,
        )
        launched = None
        intercept_predicted = None

        def launch_policy_allows(tactical=False):
            policy = self.doctrine.data["launch_decision"].get(
                "side_policies", {}).get(fighter.side, {})
            allowed_states = policy.get("allowed_states")
            if allowed_states is not None and self.state not in allowed_states:
                return False
            maximum_range = policy.get("maximum_range_m")
            if maximum_range is not None and (
                    combat_track is None or combat_track.range_m > maximum_range):
                return False
            if tactical and not policy.get(
                    "tactical_launch_exception",
                    self.doctrine.defaults.get("tactical_launch_exception", False)):
                return False
            if policy.get("require_target_closing", False):
                if combat_track is None:
                    return False
                own = aircraft_kinematics(fighter.identifier, fighter.state)
                relative_position = combat_track.target_position_ned_m - own.position_ned_m
                distance = float(np.linalg.norm(relative_position))
                if distance <= 1e-9:
                    return False
                relative_velocity = (
                    combat_track.target_velocity_ned_mps - own.velocity_ned_mps)
                range_rate = float(np.dot(relative_velocity, relative_position / distance))
                if range_rate >= 0.0:
                    return False
            return True

        def fire(score, tactical=False):
            nonlocal intercept_predicted, assessment
            if not launch_policy_allows(tactical):
                return None
            if not fuel_above_bingo(fighter, self.doctrine.data["simulation"]["fuel_bingo_lb"]):
                return None
            duplicate_engagement = (
                combat_track is not None and
                any(m.active and m.target_id == combat_track.target_id and
                    (getattr(m, "launcher_side", None) == fighter.side or
                     (getattr(m, "launcher_side", None) is None and
                      (m.launcher_id == fighter.identifier or
                       m.launcher_id in fighter.team_member_ids)))
                    for m in missiles)
            )
            duplicate_blocked = (
                duplicate_engagement and
                self.doctrine.data["launch_decision"]["prohibit_duplicate_engagement"])
            if not fighter.launcher.can_launch(
                    time_s, combat_track, replace(score, is_authorized=True)):
                return None
            launcher = aircraft_kinematics(fighter.identifier, fighter.state)
            needs_intercept_check = (
                not tactical or not score.is_authorized or
                duplicate_blocked
            )
            if needs_intercept_check:
                intercept_predicted = bool(
                    combat_track is not None and predict_intercept(
                        launcher, combat_track,
                        high_lob=fighter.launcher.high_lob_enabled))
            if not tactical and not intercept_predicted:
                return None
            if duplicate_blocked and not intercept_predicted:
                return None
            if not score.is_authorized:
                if (not intercept_predicted or
                        not (duplicate_blocked or tracking > 2)):
                    return None
                # Do not let salvo saturation reject an otherwise viable intercept.
                score = replace(score, is_authorized=True)
            if not fighter.launcher.can_launch(time_s, combat_track, score):
                return None
            if guidance_provider is None:
                allocator = TeamAllocator(self.doctrine)
                provider = allocator.launch_provider(
                    fighter, combat_track, [fighter], {fighter.identifier: tracks}, missiles, time_s)
            else:
                provider = guidance_provider(fighter, combat_track)
            if provider is None:
                assessment = replace(score, g_guidance=0.0, d_value_m=0.0, is_authorized=False)
                return None
            assessment = replace(score, g_guidance=1.0)
            missile = fighter.launcher.try_launch(time_s, launcher, combat_track, assessment)
            if missile is not None:
                missile.launcher_side = fighter.side
                missile.guidance_provider_id = provider
                if on_launch:
                    on_launch(missile)
                else:
                    missiles.append(missile)
                    fighter.guidance_missile_ids += (missile.identifier,)
                    if fighter.guidance_target_id is None:
                        fighter.guidance_target_id = missile.target_id
            return missile

        launched = fire(assessment) if self.doctrine.data["launch_decision"].get(
            "automatic", True) else None
        track, events, conditions = self.observe(fighter, tracks, missiles, time_s)
        matched = self.doctrine.matching_rules(
            self.state, fighter.role, events, conditions, fighter.side)
        rule = matched[0] if matched else None
        branch = rule.get("decision") if rule else None
        tactical_launched = False
        if (launched is None and branch and
                "TACTICAL_LAUNCH" in branch.get("choose_one", ()) and
                launch_policy_allows(tactical=True)):
            assessment = evaluate_launch_condition(
                combat_track, fighter.launcher.remaining, tracking,
                under_threat, tactical=True)
            launched = fire(assessment, tactical=True)
            tactical_launched = launched is not None
            if launched is not None and fighter.launcher.remaining > 0:
                track, events, conditions = self.observe(fighter, tracks, missiles, time_s)
                matched = self.doctrine.matching_rules(
                    self.state, fighter.role, events, conditions, fighter.side)
                rule = matched[0] if matched else None
                branch = rule.get("decision") if rule else None
        next_state = rule["next_state"] if rule else self.state
        turn_scores = ()
        maneuver_track = track
        maneuver_target_id = getattr(fighter, "maneuver_target_id", None)
        if maneuver_target_id is not None:
            contact = next(
                (item for item in getattr(observation, "sef", ())
                 if item.identifier == maneuver_target_id),
                None,
            )
            if contact is not None:
                position, velocity = contact.position_ned_m, contact.velocity_ned_mps
            elif maneuver_target_id in fighter.awacs_estimates:
                position, velocity = fighter.awacs_estimates[maneuver_target_id]
            else:
                maneuver_track = next(
                    (item for item in tracks if item.target_id == maneuver_target_id), track)
                position = velocity = None
            if position is not None:
                own_for_maneuver = aircraft_kinematics(fighter.identifier, fighter.state)
                delta = position - own_for_maneuver.position_ned_m
                distance = float(np.linalg.norm(delta))
                identifier = maneuver_target_id
                los = delta / max(distance, 1e-9)
                body_los = own_for_maneuver.body_to_ned.T @ los
                maneuver_track = RadarTrack(
                    identifier, distance, los, position, velocity,
                    math.atan2(-body_los[2], math.hypot(body_los[0], body_los[1])),
                    math.atan2(body_los[1], body_los[0]),
                )

        def choose(options):
            nonlocal turn_scores
            selected, turn_scores = choose_turn(
                options, fighter, maneuver_track, self.doctrine.defaults)
            return selected

        actions = action_list(rule.get("action"), choose) if rule else []
        if maneuver_target_id is not None:
            actions = [
                choose(("TURN_AGAINST_FIGHTER_RIGHT", "TURN_AGAINST_FIGHTER_LEFT"))
                if action == "TURN_AGAINST_FIGHTER" else action
                for action in actions
            ]
        if branch and "tactical_launch_branch" in branch:
            key = "tactical_launch_branch" if tactical_launched else "no_tactical_launch_branch"
            actions += action_list(branch[key], choose)
        movement = tuple(a for a in actions if a not in ("LAUNCH", "LAUNCH_OPTIONAL")) or previous_actions
        self.previous_actions = movement
        evade_maneuver = next(
            (action for action in movement if action in (
                "MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT", "TURN_AGAINST_MISSILE")),
            None,
        )
        if evade_maneuver is None:
            self.evade_maneuver_action = None
            self.evade_maneuver_started_s = None
            self.evade_failure_emitted = False
        elif evade_maneuver != self.evade_maneuver_action:
            self.evade_maneuver_action = evade_maneuver
            self.evade_maneuver_started_s = time_s
            self.evade_failure_emitted = False
        launch_action = "TACTICAL_LAUNCH" if tactical_launched else "LAUNCH"
        actions = ((launch_action,) if launched is not None else ()) + movement
        self.state = next_state
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        self.last_decision = Decision(
            next_state, tuple(actions), rule["id"] if rule else None, track, assessment,
            frozenset(events), frozenset(conditions), previous_state, previous_actions,
            tuple(r["id"] for r in matched), tuple(actions),
            launched.identifier if launched is not None else None,
            getattr(fighter, "assigned_target_id", None),
            tuple(getattr(fighter, "guidance_missile_ids", ())),
            assessment_target_id,
            engagement_angles(own.position_ned_m, own.forward_ned,
                              track.target_position_ned_m, track.target_velocity_ned_mps) if track else (),
            turn_scores,
            assessment_range_m,
            intercept_predicted,
            getattr(fighter, "guidance_target_id", None),
            getattr(launched, "guidance_provider_id", None),
        )
        return self.last_decision
