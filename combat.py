"""Simplified air-combat sensors, warnings, and AMRAAM guidance models."""

from dataclasses import dataclass
import copy
import math

import numpy as np

from f16_tables import F16Tables
from frames import quat_to_dcm


G = 9.80665


def high_lob_pitch_rad(expected_pitch_rad, distance_m):
    """Apply theta_e = min(max(theta_e, 0.5625*d), 45), in degrees and km."""
    if not math.isfinite(expected_pitch_rad):
        raise ValueError("Expected pitch must be finite")
    if not math.isfinite(distance_m) or distance_m < 0.0:
        raise ValueError("Distance must be finite and nonnegative")
    return math.radians(
        min(max(math.degrees(expected_pitch_rad), 0.5625 * (distance_m / 1000.0)), 45.0)
    )


@dataclass(frozen=True)
class KinematicState:
    identifier: str
    position_ned_m: np.ndarray
    velocity_ned_mps: np.ndarray
    forward_ned: np.ndarray
    body_to_ned: np.ndarray | None = None


@dataclass(frozen=True)
class RadarTrack:
    target_id: str
    range_m: float
    line_of_sight_ned: np.ndarray
    target_position_ned_m: np.ndarray
    target_velocity_ned_mps: np.ndarray
    pitch_error_rad: float
    yaw_error_rad: float


def aircraft_kinematics(identifier, state):
    """Convert the F-16 state vector to the common NED kinematic format."""
    q = np.asarray(state[9:13], dtype=float)
    dcm_body_to_ned = quat_to_dcm(q)
    return KinematicState(
        identifier=identifier,
        position_ned_m=np.asarray(state[6:9], dtype=float).copy(),
        velocity_ned_mps=dcm_body_to_ned @ np.asarray(state[0:3], dtype=float),
        forward_ned=dcm_body_to_ned[:, 0],
        body_to_ned=dcm_body_to_ned,
    )


class FireControlRadar:
    # Replace these simplified FCR limits when radar test data is available.
    detection_range_m = 100_000.0
    half_angle_rad = math.radians(60.0)
    # None selects the local 0.04-Mach notch; a numeric override is in m/s.
    ground_clutter_radial_speed_mps = None

    def __init__(self):
        self.hard_lock_target_id = None

    def scan(self, own, candidates):
        """Return tracks inside the FCR cone, excluding cluttered look-down tracks."""
        tracks = []
        clutter_threshold = self.ground_clutter_radial_speed_mps
        if clutter_threshold is None:
            clutter_threshold = 0.04 * F16Tables.speed_of_sound(-own.position_ned_m[2])
        for target in candidates:
            relative_position = target.position_ned_m - own.position_ned_m
            distance = float(np.linalg.norm(relative_position))
            if distance < 1e-6 or distance > self.detection_range_m:
                continue

            line_of_sight = relative_position / distance
            look_angle = math.acos(float(np.clip(np.dot(own.forward_ned, line_of_sight), -1.0, 1.0)))
            if look_angle > self.half_angle_rad:
                continue

            relative_velocity = target.velocity_ned_mps - own.velocity_ned_mps
            closing_speed = -float(np.dot(relative_velocity, line_of_sight))
            looking_down = relative_position[2] > 0.0
            if looking_down and abs(closing_speed) < clutter_threshold:
                continue

            if own.body_to_ned is None:
                pitch_error = math.asin(float(np.clip(-line_of_sight[2], -1.0, 1.0)))
                yaw_error = math.atan2(line_of_sight[1], line_of_sight[0])
            else:
                line_of_sight_body = own.body_to_ned.T @ line_of_sight
                pitch_error = math.atan2(
                    -line_of_sight_body[2],
                    math.hypot(line_of_sight_body[0], line_of_sight_body[1]),
                )
                yaw_error = math.atan2(line_of_sight_body[1], line_of_sight_body[0])

            tracks.append(
                RadarTrack(
                    target_id=target.identifier,
                    range_m=distance,
                    line_of_sight_ned=line_of_sight,
                    target_position_ned_m=target.position_ned_m.copy(),
                    target_velocity_ned_mps=target.velocity_ned_mps.copy(),
                    pitch_error_rad=pitch_error,
                    yaw_error_rad=yaw_error,
                )
            )
        return tracks

    def set_hard_lock(self, target_id, tracks):
        self.hard_lock_target_id = (
            target_id
            if target_id is not None and any(track.target_id == target_id for track in tracks)
            else None
        )


class RadarWarningReceiver:
    def __init__(self):
        self.lock_alert = False
        self.locking_emitter_id = None

    def update(self, own_id, enemy_radar, enemy_kinematics, own_kinematics):
        tracks = enemy_radar.scan(enemy_kinematics, [own_kinematics])
        locked = next((track for track in tracks
                       if track.target_id == own_id
                       and track.target_id == enemy_radar.hard_lock_target_id), None)
        self.lock_alert = locked is not None
        self.locking_emitter_id = enemy_kinematics.identifier if locked else None
        return locked


class MissileWarningSystem:
    def __init__(self):
        self.alerts = []

    def update(self, own_id, missiles):
        self.alerts = [
            {
                "missile_id": missile.identifier,
                "range_m": missile.target_range_m,
                "direction_ned": missile.target_line_of_sight_ned.copy(),
            }
            for missile in missiles
            if missile.target_id == own_id and missile.seeker_locked and missile.active
        ]
        return self.alerts


class Amraam:
    # Publicly documented mass/diameter anchors; the calibrated motor/aero values
    # below are educational assumptions, not published missile performance.
    initial_mass_kg = 162.4
    diameter_m = 0.1778
    propellant_mass_kg = 50.0
    specific_impulse_s = 300.0
    boost_duration_s = 2.0
    burn_duration_s = 6.0
    boost_impulse_fraction = 0.60
    drag_coefficient = 0.90
    seeker_range_m = 15_000.0
    seeker_half_angle_rad = math.radians(60.0)
    kill_range_m = 15.0
    navigation_constant = 3.0
    max_lateral_accel_mps2 = 30.0 * G
    lifetime_s = 90.0
    area_m2 = math.pi * (diameter_m / 2.0) ** 2

    def __init__(
        self, identifier, launcher_id, target_id, launcher, target, launch_time, *, high_lob=False
    ):
        """Initialize inherited launch velocity and a simplified rocket motor."""
        self.identifier = identifier
        self.launcher_id = launcher_id
        self.target_id = target_id
        self.position_ned_m = launcher.position_ned_m.copy()
        self.high_lob = high_lob
        self.thrust_direction_ned = None
        self.launch_pitch_rad = math.atan2(
            -launcher.forward_ned[2],
            math.hypot(launcher.forward_ned[0], launcher.forward_ned[1]),
        )
        if high_lob:
            relative_position = target.position_ned_m - launcher.position_ned_m
            expected_pitch = math.atan2(
                -relative_position[2], math.hypot(relative_position[0], relative_position[1])
            )
            self.launch_pitch_rad = high_lob_pitch_rad(
                expected_pitch, float(np.linalg.norm(relative_position))
            )
            heading = math.atan2(launcher.forward_ned[1], launcher.forward_ned[0])
            self.thrust_direction_ned = np.array([
                math.cos(self.launch_pitch_rad) * math.cos(heading),
                math.cos(self.launch_pitch_rad) * math.sin(heading),
                -math.sin(self.launch_pitch_rad),
            ])
        self.velocity_ned_mps = launcher.velocity_ned_mps.copy()
        self.mass_kg = self.initial_mass_kg
        self.propellant_remaining_kg = self.propellant_mass_kg
        self.last_target_position_ned_m = target.position_ned_m.copy()
        self.last_target_velocity_ned_mps = target.velocity_ned_mps.copy()
        self.launch_time = launch_time
        self.last_datalink_time = launch_time
        self.mode = "midcourse"
        self.seeker_locked = False
        self.seeker_acquired = False
        self.active = True
        self.destroyed_target = False
        self.target_range_m = float("inf")
        self.target_line_of_sight_ned = np.zeros(3)

    def _seeker_can_lock(self, target):
        distance = float(np.linalg.norm(target.position_ned_m - self.position_ned_m))
        return distance <= self.seeker_range_m and self._seeker_in_field_of_view(target)

    def _seeker_in_field_of_view(self, target):
        relative_position = target.position_ned_m - self.position_ned_m
        distance = float(np.linalg.norm(relative_position))
        if distance < 1e-6:
            return False
        line_of_sight = relative_position / distance
        velocity_norm = float(np.linalg.norm(self.velocity_ned_mps))
        if velocity_norm < 1e-6:
            return False
        look_angle = math.acos(
            float(np.clip(np.dot(self.velocity_ned_mps / velocity_norm, line_of_sight), -1.0, 1.0))
        )
        return (look_angle <= self.seeker_half_angle_rad
                or math.isclose(look_angle, self.seeker_half_angle_rad,
                                rel_tol=0., abs_tol=1e-12))

    def _update_seeker(self, target):
        self.seeker_locked = self._seeker_can_lock(target)
        if self.seeker_locked:
            self.seeker_acquired = True
            self.mode = "terminal"
        elif self.seeker_acquired and not self._seeker_in_field_of_view(target):
            self.active = False
            self.mode = "miss"

    @classmethod
    def motor_thrust_n(cls, elapsed_s):
        if elapsed_s < 0.0 or elapsed_s >= cls.burn_duration_s:
            return 0.0
        total_impulse = cls.propellant_mass_kg * cls.specific_impulse_s * G
        boost_impulse = total_impulse * cls.boost_impulse_fraction
        if elapsed_s < cls.boost_duration_s:
            return boost_impulse / cls.boost_duration_s
        sustain_duration = cls.burn_duration_s - cls.boost_duration_s
        return (total_impulse - boost_impulse) / sustain_duration

    def _acceleration(self, elapsed_s, target_position, target_velocity, thrust_n=None):
        velocity = self.velocity_ned_mps
        speed = float(np.linalg.norm(velocity))
        velocity_direction = velocity / max(speed, 1e-9)
        relative_position = target_position - self.position_ned_m
        distance = float(np.linalg.norm(relative_position))
        if distance < 1e-9:
            return np.array([0.0, 0.0, G])

        line_of_sight = relative_position / distance
        relative_velocity = target_velocity - velocity
        closing_speed = max(0.0, -float(np.dot(relative_velocity, line_of_sight)))
        los_rate = (
            relative_velocity - np.dot(relative_velocity, line_of_sight) * line_of_sight
        ) / distance
        guidance_accel = self.navigation_constant * closing_speed * los_rate
        guidance_accel -= np.dot(guidance_accel, velocity_direction) * velocity_direction
        guidance_norm = float(np.linalg.norm(guidance_accel))
        if guidance_norm > self.max_lateral_accel_mps2:
            guidance_accel *= self.max_lateral_accel_mps2 / guidance_norm

        thrust = self.motor_thrust_n(elapsed_s) if thrust_n is None else thrust_n
        thrust_direction = self.thrust_direction_ned
        if thrust_direction is None:
            thrust_direction = velocity_direction
        thrust_accel = thrust / max(self.mass_kg, 1e-9) * thrust_direction
        altitude = max(0.0, -float(self.position_ned_m[2]))
        density = F16Tables.rho(altitude)
        drag = (
            0.5 * density * self.drag_coefficient * self.area_m2 * speed * velocity
            / max(self.mass_kg, 1e-9)
        )
        return thrust_accel + guidance_accel - drag + np.array([0.0, 0.0, G])

    def step(self, dt, time_s, target, datalink_track):
        if not self.active:
            return
        if time_s - self.launch_time >= self.lifetime_s:
            self.active = False
            self.mode = "expired"
            return

        if dt <= 0.0:
            raise ValueError("Missile timestep must be positive")

        previous_target_position = target.position_ned_m - target.velocity_ned_mps * dt
        if datalink_track is not None:
            self.last_target_position_ned_m = datalink_track.target_position_ned_m.copy()
            self.last_target_velocity_ned_mps = datalink_track.target_velocity_ned_mps.copy()
            self.last_datalink_time = time_s

        self._update_seeker(target)
        if not self.active:
            return
        if self.seeker_locked:
            guidance_position = target.position_ned_m
            guidance_velocity = target.velocity_ned_mps
        else:
            self.mode = "midcourse"
            elapsed_since_update = time_s - self.last_datalink_time
            guidance_position = self.last_target_position_ned_m + elapsed_since_update * self.last_target_velocity_ned_mps
            guidance_velocity = self.last_target_velocity_ned_mps

        start_position = self.position_ned_m.copy()
        start_velocity = self.velocity_ned_mps.copy()
        elapsed_s = time_s - self.launch_time
        midpoint_elapsed_s = elapsed_s - 0.5 * dt
        thrust = self.motor_thrust_n(midpoint_elapsed_s)
        if thrust > 0.0 and self.propellant_remaining_kg > 0.0:
            consumed = min(
                self.propellant_remaining_kg,
                thrust * dt / (self.specific_impulse_s * G),
            )
            self.propellant_remaining_kg -= consumed
            self.mass_kg -= consumed
        else:
            thrust = 0.0
        acceleration = self._acceleration(
            midpoint_elapsed_s, guidance_position, guidance_velocity, thrust,
        )
        self.velocity_ned_mps += acceleration * dt
        self.position_ned_m += 0.5 * (start_velocity + self.velocity_ned_mps) * dt

        relative_start = previous_target_position - start_position
        relative_end = target.position_ned_m - self.position_ned_m
        relative_change = relative_end - relative_start
        closest_fraction = float(np.clip(
            -np.dot(relative_start, relative_change)
            / max(float(np.dot(relative_change, relative_change)), 1e-9),
            0.0, 1.0,
        ))
        closest_approach = relative_start + closest_fraction * relative_change
        actual_relative_position = target.position_ned_m - self.position_ned_m
        self.target_range_m = float(np.linalg.norm(actual_relative_position))
        self.target_line_of_sight_ned = actual_relative_position / max(self.target_range_m, 1e-6)
        if min(self.target_range_m, float(np.linalg.norm(closest_approach))) <= self.kill_range_m:
            self.active = False
            self.destroyed_target = True
            self.mode = "hit"
        else:
            self._update_seeker(target)


class AmraamLauncher:
    missile_count = 6
    launch_range_m = 80_000.0
    max_pitch_error_rad = math.radians(30.0)
    max_yaw_error_rad = math.radians(60.0)
    launch_interval_s = 5.0
    high_lob_enabled = True

    def __init__(self, launcher_id):
        self.launcher_id = launcher_id
        self.remaining = self.missile_count
        self.next_launch_time = 0.0
        self._sequence = 0

    def can_launch(self, time_s, track, launch_assessment):
        return not (
            self.remaining <= 0
            or not launch_envelope_satisfied(track)
            or not launch_assessment.is_authorized
            or not math.isfinite(time_s)
            or time_s < self.next_launch_time
        )

    def try_launch(self, time_s, launcher, track, launch_assessment):
        if not self.can_launch(time_s, track, launch_assessment):
            return None

        self._sequence += 1
        self.remaining -= 1
        self.next_launch_time = time_s + self.launch_interval_s
        target = KinematicState(
            identifier=track.target_id,
            position_ned_m=track.target_position_ned_m,
            velocity_ned_mps=track.target_velocity_ned_mps,
            forward_ned=np.zeros(3),
        )
        return Amraam(
            identifier=f"{self.launcher_id}-AIM120-{self._sequence}",
            launcher_id=self.launcher_id,
            target_id=track.target_id,
            launcher=launcher,
            target=target,
            launch_time=time_s,
            high_lob=self.high_lob_enabled,
        )


def predict_intercept(launcher, track, *, high_lob):
    """Predict a shot against the observed target moving at constant velocity."""
    for vector in (launcher.position_ned_m, launcher.velocity_ned_mps,
                   launcher.forward_ned, track.target_position_ned_m,
                   track.target_velocity_ned_mps):
        if not np.isfinite(vector).all():
            raise ValueError("Intercept prediction requires finite kinematics")
    target = KinematicState(
        track.target_id, track.target_position_ned_m.copy(),
        track.target_velocity_ned_mps.copy(), np.zeros(3),
    )
    missile = Amraam("prediction", launcher.identifier, target.identifier,
                     launcher, target, 0.0, high_lob=high_lob)
    dt = 0.05
    initial_position = target.position_ned_m.copy()
    for index in range(1, math.ceil(missile.lifetime_s / dt) + 1):
        time_s = index * dt
        target = KinematicState(
            target.identifier, initial_position + target.velocity_ned_mps * time_s,
            target.velocity_ned_mps, target.forward_ned,
        )
        missile.step(dt, time_s, target, None)
        if not missile.active:
            break
    return missile.destroyed_target


def predict_terminal_time(missile, track, time_s):
    """Estimate time to seeker acquisition against the current constant-velocity track."""
    if track.target_id != missile.target_id:
        raise ValueError("Guidance prediction track must match the missile target")
    if not all(np.isfinite(vector).all() for vector in (
            track.target_position_ned_m, track.target_velocity_ned_mps)):
        raise ValueError("Guidance prediction requires finite target kinematics")
    forecast = copy.copy(missile)
    forecast.position_ned_m = missile.position_ned_m.copy()
    forecast.velocity_ned_mps = missile.velocity_ned_mps.copy()
    forecast.last_target_position_ned_m = track.target_position_ned_m.copy()
    forecast.last_target_velocity_ned_mps = track.target_velocity_ned_mps.copy()
    forecast.last_datalink_time = time_s
    target = KinematicState(
        track.target_id, track.target_position_ned_m.copy(),
        track.target_velocity_ned_mps.copy(), np.zeros(3),
    )
    remaining = max(0.0, missile.launch_time + missile.lifetime_s - time_s)
    if remaining <= 0.0:
        return None
    if forecast._seeker_can_lock(target):
        return 0.0
    dt = 0.1
    for index in range(1, math.ceil(remaining / dt) + 1):
        elapsed = min(index * dt, remaining)
        step_dt = min(dt, remaining - (index - 1) * dt)
        target = KinematicState(
            track.target_id, track.target_position_ned_m + track.target_velocity_ned_mps * elapsed,
            track.target_velocity_ned_mps, np.zeros(3),
        )
        Amraam.step(forecast, step_dt, time_s + elapsed, target, None)
        if forecast.seeker_locked:
            return elapsed
        if not forecast.active:
            break
    return None


@dataclass(frozen=True)
class LaunchAssessment:
    g_fire: float
    g_left: float
    g_track: float
    d_value_m: float
    is_authorized: bool
    g_guidance: float | None = None


def launch_envelope_satisfied(track):
    return (
        track is not None
        and math.isfinite(track.range_m)
        and 0.0 < track.range_m <= AmraamLauncher.launch_range_m
        and math.isfinite(track.pitch_error_rad)
        and abs(track.pitch_error_rad) <= AmraamLauncher.max_pitch_error_rad
        and math.isfinite(track.yaw_error_rad)
        and abs(track.yaw_error_rad) <= AmraamLauncher.max_yaw_error_rad
    )


def evaluate_launch_condition(
    track, missiles_remaining, tracking_missiles, under_threat, *, tactical=False,
    guidance_available=None,
):
    """Assess either a value-distance shot or an explicitly requested tactical shot."""
    max_launch_range_m = AmraamLauncher.launch_range_m
    missile_capacity = AmraamLauncher.missile_count

    if (
        not math.isfinite(missiles_remaining)
        or int(missiles_remaining) != missiles_remaining
        or not 0 <= missiles_remaining <= missile_capacity
        or not math.isfinite(tracking_missiles)
        or int(tracking_missiles) != tracking_missiles
        or tracking_missiles < 0
    ):
        raise ValueError("Missile counts must be nonnegative integers within launcher capacity")

    if not launch_envelope_satisfied(track):
        return LaunchAssessment(0.0, 0.0, 0.0, 0.0, False)

    g_fire = min(1.0, 3.0 - 20.0 * track.range_m / (9.0 * max_launch_range_m))
    g_left = (missiles_remaining + missile_capacity - 2.0) / (2.0 * missile_capacity - 2.0)
    danger = 1.0 if under_threat else 0.0
    if track.range_m >= 60_000.0:
        g_track = min(1.0, 1.0 - 0.5 * tracking_missiles)
    elif track.range_m >= 20_000.0:
        g_track = min(1.0, 1.2 - 2.0 * tracking_missiles / 5.0 + danger / 4.0)
    else:
        g_track = min(1.0, 1.0 - 0.5 * tracking_missiles + danger)

    if guidance_available is not None and not isinstance(guidance_available, bool):
        raise ValueError("guidance_available must be a boolean")
    g_guidance = None if guidance_available is None else float(guidance_available)
    d_value_m = g_fire * g_left * g_track * (1.0 if g_guidance is None else g_guidance) * max_launch_range_m
    is_authorized = missiles_remaining > 0 and (
        (g_fire != 0.0 and tracking_missiles <= 2)
        if tactical else track.range_m <= d_value_m
    ) and guidance_available is not False
    return LaunchAssessment(
        g_fire=g_fire,
        g_left=g_left,
        g_track=g_track,
        d_value_m=d_value_m,
        is_authorized=is_authorized,
        g_guidance=g_guidance,
    )
