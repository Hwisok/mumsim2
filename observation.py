"""Per-aircraft snapshots in the four SECA observation categories."""

from dataclasses import dataclass
import math

import numpy as np

from combat import KinematicState
from frames import euler_from_quat


@dataclass(frozen=True)
class FriendlyAircraftState:
    identifier: str
    position_ned_m: np.ndarray
    attitude_ypr_rad: tuple[float, float, float]
    velocity_ned_mps: np.ndarray
    fuel_remaining_lb: float
    missiles_remaining: int
    radar_warning: bool
    missile_warning: bool


@dataclass(frozen=True)
class EnemyAircraftState:
    identifier: str
    position_ned_m: np.ndarray
    velocity_ned_mps: np.ndarray
    source: str
    observed_at_s: float


@dataclass(frozen=True)
class FriendlyMissileState:
    launcher_id: str
    identifier: str
    target_id: str
    guidance_aircraft_id: str | None
    position_ned_m: np.ndarray
    attitude_ypr_rad: tuple[float, float, float]
    velocity_ned_mps: np.ndarray
    terminal_guidance: bool


@dataclass(frozen=True)
class MissileWarning:
    missile_id: str
    distance_m: float
    azimuth_rad: float
    elevation_rad: float


@dataclass(frozen=True)
class ObservationSet:
    time_s: float
    own: KinematicState
    own_state: np.ndarray
    side: str
    role: str
    fuel_remaining_lb: float
    missiles_remaining: int
    rwr_lock_alert: bool
    rwr_emitter_id: str | None
    sff: tuple[FriendlyAircraftState, ...]
    sef: tuple[EnemyAircraftState, ...]
    sfm: tuple[FriendlyMissileState, ...]
    sem: tuple[MissileWarning, ...]


def missile_attitude(velocity_ned_mps):
    north, east, down = velocity_ned_mps
    yaw = math.atan2(east, north)
    pitch = math.atan2(-down, math.hypot(north, east))
    return yaw, pitch, 0.0


def build_observation(fighter, fighters, kinematics, tracks, missiles, time_s,
                      awacs_update_s):
    own = kinematics[fighter.identifier]
    sff = tuple(
        FriendlyAircraftState(
            teammate.identifier,
            kinematics[teammate.identifier].position_ned_m.copy(),
            tuple(float(value) for value in reversed(euler_from_quat(teammate.state[9:13]))),
            kinematics[teammate.identifier].velocity_ned_mps.copy(),
            teammate.fuel_remaining_lb,
            teammate.launcher.remaining,
            teammate.rwr.lock_alert,
            bool(teammate.mws.alerts),
        )
        for teammate in sorted(fighters, key=lambda item: item.identifier)
        if teammate.alive and teammate.side == fighter.side
    )

    estimates = {
        identifier: (position, velocity, "awacs", awacs_update_s)
        for identifier, (position, velocity) in fighter.awacs_estimates.items()
    }
    for track in tracks:
        source = "fcr+awacs" if track.target_id in estimates else "fcr"
        estimates[track.target_id] = (
            track.target_position_ned_m, track.target_velocity_ned_mps, source, time_s)
    sef = tuple(
        EnemyAircraftState(identifier, np.asarray(position, dtype=float).copy(),
                           np.asarray(velocity, dtype=float).copy(), source, observed_at)
        for identifier, (position, velocity, source, observed_at) in sorted(estimates.items())
    )

    team_ids = {teammate.identifier for teammate in fighters if teammate.side == fighter.side}
    sfm = tuple(
        FriendlyMissileState(
            missile.launcher_id,
            missile.identifier,
            missile.target_id,
            getattr(missile, "guidance_provider_id", None),
            missile.position_ned_m.copy(),
            missile_attitude(missile.velocity_ned_mps),
            missile.velocity_ned_mps.copy(),
            missile.mode == "terminal",
        )
        for missile in sorted(missiles, key=lambda item: item.identifier)
        if missile.active and missile.launcher_id in team_ids
    )

    sem = []
    for alert in sorted(fighter.mws.alerts, key=lambda item: item["missile_id"]):
        direction_body = own.body_to_ned.T @ -alert["direction_ned"]
        azimuth = math.atan2(direction_body[1], direction_body[0])
        elevation = math.atan2(
            -direction_body[2], math.hypot(direction_body[0], direction_body[1]))
        sem.append(MissileWarning(alert["missile_id"], alert["range_m"], azimuth, elevation))

    return ObservationSet(
        time_s, own, fighter.state.copy(), fighter.side, fighter.role,
        fighter.fuel_remaining_lb, fighter.launcher.remaining,
        fighter.rwr.lock_alert, fighter.rwr.locking_emitter_id,
        sff, sef, sfm, tuple(sem),
    )
