"""Single-fighter decisions coupled to sensors, weapons and 6-DOF stepping."""

from dataclasses import dataclass, field
import math
import numpy as np

from combat import AmraamLauncher, FireControlRadar, MissileWarningSystem, RadarWarningReceiver, aircraft_kinematics
from allocation import TeamAllocator
from control import apply_actions, fighter_controls
from decision import Doctrine, FighterDecision
from fighter6dof import Fighter6DOF
from frames import quat_normalize
from f16_tables import F16Tables
from integrator import rk4_step
from observation import ObservationSet, build_observation

AWACS_UPDATE_PERIOD_S = 5.0
AWACS_POSITION_ERROR_M = 200.0
AWACS_VELOCITY_ERROR_MPS = 0.04 * 340.3
MAX_SCENARIO_TIME_S = 900.0
FUEL_ENDURANCE_S = MAX_SCENARIO_TIME_S


@dataclass
class ScenarioFighter:
    identifier: str
    side: str
    role: str
    state: np.ndarray
    color: str
    initial_state: str = "CRUISE"
    radar: FireControlRadar = field(default_factory=FireControlRadar)
    rwr: RadarWarningReceiver = field(default_factory=RadarWarningReceiver)
    mws: MissileWarningSystem = field(default_factory=MissileWarningSystem)
    launcher: AmraamLauncher = field(init=False)
    awacs_estimates: dict = field(default_factory=dict)
    heading_command_rad: float = 0.0
    alive: bool = True
    rwr_alerted: bool = False
    mws_alerted: bool = False
    enemy_elimination_confirmed: bool = False
    altitude_command_m: float | None = None
    speed_command_mps: float | None = None
    control_actions: tuple | None = None
    control_anchor: tuple = (0.0, 0.0, 0.0)
    turn_action: str | None = None
    turn_heading_rad: float | None = None
    maneuver_target_id: str | None = None
    home_position_ned_m: np.ndarray = field(init=False)
    home_heading_rad: float = field(init=False)
    decision: FighterDecision | None = field(default=None, repr=False)
    assigned_target_id: str | None = None
    guidance_missile_ids: tuple = ()
    guidance_target_id: str | None = None
    assignment_enabled: bool = False
    assignment_is_fallback: bool = False
    fuel_capacity_lb: float = 7000.0
    fuel_remaining_lb: float = 7000.0
    team_member_ids: frozenset = field(default_factory=frozenset)
    observation: ObservationSet | None = field(default=None, repr=False)

    @property
    def fuel_capacity_s(self):
        return FUEL_ENDURANCE_S

    @property
    def fuel_remaining_s(self):
        """Legacy fuel-fraction scale, not a prediction of remaining flight time."""
        return self.fuel_capacity_s * self.fuel_remaining_lb / self.fuel_capacity_lb

    @fuel_remaining_s.setter
    def fuel_remaining_s(self, value):
        self.fuel_remaining_lb = self.fuel_capacity_lb * value / self.fuel_capacity_s

    def __post_init__(self):
        self.launcher = AmraamLauncher(self.identifier)
        self.home_position_ned_m = self.state[6:9].copy()
        self.home_heading_rad = self.heading_command_rad


def active_track_count(missiles, target_id):
    return sum(missile.active and missile.target_id == target_id for missile in missiles)


def update_awacs_estimates(fighters, kinematics, rng, position_sigma=AWACS_POSITION_ERROR_M,
                           velocity_sigma_mach=0.04, detection_range_m=None):
    for fighter in fighters:
        fighter.awacs_estimates = {}
        if not fighter.alive:
            continue
        own_state = kinematics[fighter.identifier]
        detection_range = (
            detection_range_m.get(fighter.side)
            if isinstance(detection_range_m, dict) else detection_range_m
        )
        for target in fighters:
            if target.alive and target.side != fighter.side:
                target_state = kinematics[target.identifier]
                distance = float(np.linalg.norm(
                    target_state.position_ned_m - own_state.position_ned_m
                ))
                if detection_range is not None and distance > detection_range:
                    continue
                velocity_sigma = velocity_sigma_mach * F16Tables.speed_of_sound(-target.state[8])
                fighter.awacs_estimates[target.identifier] = (
                    target_state.position_ned_m + rng.normal(0, position_sigma, size=3),
                    target_state.velocity_ned_mps + rng.normal(0, velocity_sigma, size=3),
                )


class ScenarioEnvironment:
    def __init__(self, fighters, trim, dt=0.05, seed=20261011, doctrine=None):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.fighters = fighters
        self.trim = trim
        self.dt = dt
        self.time_s = 0.0
        self.missiles = []
        self.last_decisions = []
        self.model = Fighter6DOF()
        self.rng = np.random.default_rng(seed)
        self.doctrine = doctrine or Doctrine()
        config = self.doctrine.data["simulation"]
        self.blue_base_position_ne_m = np.asarray(
            config["blue_base_position_ne_m"], dtype=float)
        if (self.blue_base_position_ne_m.shape != (2,) or
                not np.isfinite(self.blue_base_position_ne_m).all()):
            raise ValueError("Blue base position must contain finite north/east coordinates")
        self.red_base_arrival_radius_m = float(config["red_base_arrival_radius_m"])
        if not math.isfinite(self.red_base_arrival_radius_m) or self.red_base_arrival_radius_m <= 0:
            raise ValueError("Red base arrival radius must be finite and positive")
        self.objective_result = None
        self.objective_reason = None
        self.allocator = TeamAllocator(self.doctrine)
        self.next_awacs_update_s = 0.0
        self.last_awacs_update_s = 0.0
        self.tracks = {}
        for fighter in fighters:
            fighter.decision = FighterDecision(self.doctrine, fighter.initial_state)
            fighter.team_member_ids = frozenset(f.identifier for f in fighters if f.side == fighter.side)
            fuel_fraction = fighter.fuel_remaining_lb / fighter.fuel_capacity_lb
            fighter.fuel_capacity_lb = self.doctrine.data["simulation"]["initial_fuel_lb"]
            if not math.isfinite(fighter.fuel_capacity_lb) or fighter.fuel_capacity_lb <= 0:
                raise ValueError("Initial fuel must be finite and positive")
            fighter.fuel_remaining_lb = fuel_fraction * fighter.fuel_capacity_lb
        self.refresh_sensors()
        self.allocator.targets(self.fighters, self.tracks, self.time_s)
        self.refresh_rwr_locks()
        self.allocator.guidance(self.fighters, self.tracks, self.missiles, self.time_s)
        self.refresh_observations()
        self.update_objective()

    def update_objective(self):
        if self.objective_result is not None:
            return
        red_fighters = [fighter for fighter in self.fighters if fighter.side == "Red"]
        if any(
                fighter.alive and
                np.linalg.norm(fighter.state[6:8] - self.blue_base_position_ne_m)
                <= self.red_base_arrival_radius_m
                for fighter in red_fighters):
            self.objective_result = "Red"
            self.objective_reason = "base_reached"
        elif red_fighters and not any(fighter.alive for fighter in red_fighters):
            self.objective_result = "Blue"
            self.objective_reason = "red_force_eliminated"

    def finish_at_time_limit(self):
        self.update_objective()
        if self.objective_result is None:
            self.objective_result = "Blue"
            self.objective_reason = "time_limit"

    def refresh_sensors(self):
        living = [fighter for fighter in self.fighters if fighter.alive]
        self.kinematics = {f.identifier: aircraft_kinematics(f.identifier, f.state) for f in living}
        if self.time_s + 1e-9 >= self.next_awacs_update_s:
            config = self.doctrine.data["simulation"]
            update_awacs_estimates(self.fighters, self.kinematics, self.rng,
                                   config["awacs_position_sigma_m"], config["awacs_velocity_sigma_mach"],
                                   config["awacs_detection_range_m"])
            self.last_awacs_update_s = self.time_s
            self.next_awacs_update_s = self.time_s + 1 / config["awacs_hz"]
        live_ids = set(self.kinematics)
        for missile in self.missiles:
            if missile.active and missile.target_id not in live_ids:
                missile.active = False
                missile.seeker_locked = False
                missile.mode = "target_lost"
        self.tracks = {}
        for fighter in self.fighters:
            opponents = [other for other in self.fighters if other.side != fighter.side]
            fighter.enemy_elimination_confirmed = bool(opponents) and not any(other.alive for other in opponents)
            fighter.awacs_estimates = {key: value for key, value in fighter.awacs_estimates.items() if key in live_ids}
            fighter.mws.update(fighter.identifier, self.missiles if fighter.alive else [])
            if fighter.alive:
                self.tracks[fighter.identifier] = fighter.radar.scan(
                    self.kinematics[fighter.identifier],
                    [self.kinematics[target.identifier] for target in living if target.side != fighter.side],
                )
        self.refresh_rwr_locks()
        for fighter in self.fighters:
            fighter.rwr_alerted = fighter.rwr.lock_alert
            fighter.mws_alerted = bool(fighter.mws.alerts)
        self.refresh_observations()

    def refresh_rwr_locks(self):
        by_id = {fighter.identifier: fighter for fighter in self.fighters if fighter.alive}
        for fighter in self.fighters:
            fighter.radar.set_hard_lock(
                fighter.assigned_target_id,
                self.tracks.get(fighter.identifier, ()),
            )
            fighter.rwr.lock_alert = False
            fighter.rwr.locking_emitter_id = None
        for emitter in self.fighters:
            target_id = emitter.radar.hard_lock_target_id
            target = by_id.get(target_id)
            if target is not None and target.side != emitter.side:
                target.rwr.lock_alert = True
                target.rwr.locking_emitter_id = emitter.identifier
        for fighter in self.fighters:
            fighter.rwr_alerted = fighter.rwr.lock_alert

    def refresh_observations(self):
        for fighter in self.fighters:
            fighter.observation = (
                build_observation(fighter, self.fighters, self.kinematics,
                                  self.tracks[fighter.identifier], self.missiles,
                                  self.time_s, self.last_awacs_update_s)
                if fighter.alive else None
            )

    def step(self):
        """Return launch/hit notifications; state and clock both advance by dt."""
        self.last_decisions = []
        self.refresh_sensors()
        self.allocator.targets(self.fighters, self.tracks, self.time_s)
        self.refresh_rwr_locks()
        self.refresh_observations()
        self.allocator.guidance(self.fighters, self.tracks, self.missiles, self.time_s)
        notifications = []
        old_positions = {f.identifier: f.state[6:9].copy() for f in self.fighters if f.alive}
        def on_launch(missile):
            self.missiles.append(missile)
            self.allocator.targets(self.fighters, self.tracks, self.time_s)
            self.refresh_rwr_locks()
            self.allocator.guidance(self.fighters, self.tracks, self.missiles, self.time_s)
            self.refresh_observations()
            notifications.append(f"{self.time_s:6.1f}s {missile.launcher_id} launched {missile.identifier}")

        for fighter in self.fighters:
            if not fighter.alive:
                continue
            decision = fighter.decision.update(
                fighter, self.tracks[fighter.identifier], self.missiles, self.time_s,
                on_launch=on_launch,
                guidance_provider=lambda launcher, track: self.allocator.launch_provider(
                    launcher, track, self.fighters, self.tracks, self.missiles, self.time_s))
            if decision is not None:
                self.last_decisions.append((self.time_s, fighter.identifier, decision))
                apply_actions(fighter, decision.actions, [decision.track] if decision.track else [],
                              self.trim, self.doctrine.defaults)
            # High dynamic pressure makes the roll damping stiff at the outer step.
            substeps = max(1, math.ceil(self.dt / 0.005))
            substep = self.dt / substeps
            for index in range(substeps):
                controls = fighter_controls(fighter, self.trim)
                flow = F16Tables.fuel_flow_lb_per_s(controls[3]) if fighter.fuel_remaining_lb > 0 else 0.0
                powered_dt = min(substep, fighter.fuel_remaining_lb / flow) if flow else substep
                fighter.state = rk4_step(
                    self.model.derivatives, self.time_s + index * substep, fighter.state, powered_dt,
                    controls)
                fighter.state[9:13] = quat_normalize(fighter.state[9:13])
                fighter.fuel_remaining_lb = max(0.0, fighter.fuel_remaining_lb - flow * powered_dt)
                if powered_dt < substep:
                    fighter.fuel_remaining_lb = 0.0
                    fighter.state = rk4_step(
                        self.model.derivatives, self.time_s + index * substep + powered_dt,
                        fighter.state, substep - powered_dt, fighter_controls(fighter, self.trim))
                    fighter.state[9:13] = quat_normalize(fighter.state[9:13])
        self.time_s += self.dt
        config = self.doctrine.data["simulation"]
        living = [f for f in self.fighters if f.alive]
        casualties = set()
        for fighter in living:
            if -fighter.state[8] <= config["ground_collision_altitude_m"]:
                casualties.add(fighter.identifier)
            for other in living:
                if other.identifier <= fighter.identifier or other.side == fighter.side:
                    continue
                relative_start = old_positions[fighter.identifier] - old_positions[other.identifier]
                relative_end = fighter.state[6:9] - other.state[6:9]
                change = relative_end - relative_start
                fraction = float(np.clip(-np.dot(relative_start, change) / max(np.dot(change, change), 1e-9), 0, 1))
                if np.linalg.norm(relative_start + fraction * change) <= config["aircraft_collision_distance_m"]:
                    casualties.update((fighter.identifier, other.identifier))
        for fighter in living:
            if fighter.identifier in casualties:
                fighter.alive = False
                notifications.append(f"{self.time_s:6.1f}s {fighter.identifier} collision")
        self.update_objective()
        self.refresh_sensors()
        self.allocator.guidance(self.fighters, self.tracks, self.missiles, self.time_s)
        by_id = {f.identifier: f for f in self.fighters}
        for missile in self.missiles:
            target = by_id.get(missile.target_id)
            if not missile.active:
                continue
            if target is None or not target.alive:
                missile.active = False
                missile.seeker_locked = False
                missile.mode = "target_lost"
                continue
            track = next((t for t in self.tracks.get(getattr(missile, "guidance_provider_id", None), [])
                          if t.target_id == missile.target_id), None)
            missile.step(self.dt, self.time_s, self.kinematics[missile.target_id], track)
            if missile.destroyed_target:
                target.alive = False
                notifications.append(f"{self.time_s:6.1f}s {missile.identifier} destroyed {target.identifier}")
        self.update_objective()
        self.refresh_sensors()
        self.allocator.targets(self.fighters, self.tracks, self.time_s)
        self.refresh_rwr_locks()
        self.allocator.guidance(self.fighters, self.tracks, self.missiles, self.time_s)
        self.refresh_observations()
        return notifications

    def finished(self):
        self.update_objective()
        return self.objective_result is not None
