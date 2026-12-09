"""Observed engagement geometry and bounded, constant-velocity turn forecasts."""

import math

import numpy as np

from combat import aircraft_kinematics
from control import (
    OUT_ACTIONS, missile_warning_contacts, target_heading, turn_in_progress,
    turn_heading_error, turn_load_limits, wrap_pi,
)
from frames import euler_from_quat


def angle_deg(a, b):
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-9:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / denominator, -1, 1))))


def engagement_angles(position, own_forward, target_position, target_velocity):
    """AA uses observed enemy heading; HCA/ATA use own boresight, not flight path."""
    los = target_position - position
    return (
        angle_deg(target_velocity, los),
        angle_deg(own_forward, target_velocity),
        angle_deg(own_forward, los),
    )


def choose_turn(options, fighter, track, defaults):
    """Minimize a geometric threat proxy; this is not a calibrated kill probability."""
    committed = getattr(fighter, "turn_action", None)
    if committed in options and turn_in_progress(fighter):
        return committed, ()
    warnings = missile_warning_contacts(fighter)
    warning = min(warnings, key=lambda item: item[1], default=None)
    observation = getattr(fighter, "observation", None)
    enemies = observation.sef if observation is not None else ()
    allies = (tuple(item for item in observation.sff
                    if item.identifier != fighter.identifier)
              if observation is not None else ())
    if ((track is None and warning is None and not enemies and not allies)
            or not any("LEFT" in option for option in options)):
        return options[0], ()
    own = aircraft_kinematics(fighter.identifier, fighter.state)
    enemy_states = [(enemy.position_ned_m, enemy.velocity_ned_mps) for enemy in enemies]
    nearest_enemy = min(
        enemies,
        key=lambda enemy: (float(np.linalg.norm(
            enemy.position_ned_m - own.position_ned_m)), enemy.identifier),
        default=None,
    )
    if track is not None and not any(enemy.identifier == track.target_id for enemy in enemies):
        enemy_states.append((track.target_position_ned_m, track.target_velocity_ned_mps))
    missile_positions = [item[3] for item in warnings]
    roll, pitch, yaw = euler_from_quat(fighter.state[9:13])
    bearing = target_heading(fighter, [track] if track is not None else [])
    if track is not None:
        los = track.target_position_ned_m - own.position_ned_m
        bearing = math.atan2(los[1], los[0])
    threat_bearing = warning[2] if warning is not None else bearing
    sustained, instantaneous = turn_load_limits(fighter.state)
    horizon = defaults["turn_prediction_s"]
    speed = float(np.linalg.norm(own.velocity_ned_mps[:2]))
    scores = []
    nearest_separations = []
    continuing = []
    abort_direction = 0.
    if committed in OUT_ACTIONS and turn_in_progress(fighter):
        abort_direction = (roll if abs(roll) > math.radians(5)
                           else wrap_pi(fighter.turn_heading_rad - yaw))
    for option in options:
        emergency = option.startswith(("MISSILE_BREAK_", "EMERGENCY_"))
        if option.startswith("OFFSET_"):
            offset = float(option.split("_")[-1])
        elif option.startswith("TURN_AGAINST_FIGHTER_"):
            offset = 180.
        else:
            offset = defaults["missile_break_deg" if option.startswith("MISSILE_BREAK_") else "emergency_offset_deg"]
        reference = threat_bearing if option.startswith("MISSILE_BREAK_") else bearing
        heading = reference + math.radians(offset) * (1 if "RIGHT" in option else -1)
        heading_error = turn_heading_error(heading, yaw, option)
        # A break may interrupt an abort, but avoid rolling through wings-level
        # when another break candidate continues the actual ongoing turn.
        if (warning is not None and option.startswith("MISSILE_BREAK_")
                and abort_direction * heading_error > 0):
            continuing.append(option)
        load = instantaneous if emergency else sustained
        max_rate = 9.80665 * math.sqrt(max(load * load - 1, 0)) / max(speed, 1)
        delta = float(np.clip(heading_error, -max_rate * horizon, max_rate * horizon))
        rate = delta / horizon
        if abs(rate) > 1e-9:
            displacement = speed / rate * np.array([
                math.sin(yaw + delta) - math.sin(yaw),
                math.cos(yaw) - math.cos(yaw + delta),
                0.,
            ])
        else:
            displacement = np.array([speed * horizon * math.cos(yaw),
                                     speed * horizon * math.sin(yaw), 0.])
        displacement[2] = own.velocity_ned_mps[2] * horizon
        future_position = own.position_ned_m + displacement
        future_forward = np.array([math.cos(pitch) * math.cos(yaw + delta),
                                   math.cos(pitch) * math.sin(yaw + delta), -math.sin(pitch)])
        score = 0.
        nearest_separations.append((
            option,
            float(np.linalg.norm(
                nearest_enemy.position_ned_m + horizon * nearest_enemy.velocity_ned_mps
                - future_position,
            )) if nearest_enemy is not None else -math.inf,
        ))
        for position, velocity in enemy_states:
            enemy_position = position + horizon * velocity
            aa, hca, ata = engagement_angles(
                future_position, future_forward, enemy_position, velocity)
            distance = float(np.linalg.norm(enemy_position - future_position))
            enemy_nose_alignment = (1 - math.cos(math.radians(aa))) / 2
            crossing = (1 - math.cos(math.radians(hca))) / 2
            own_off_axis = (1 - math.cos(math.radians(ata))) / 2
            score += (enemy_nose_alignment * (1 + crossing) + 0.25 * own_off_axis) / (1 + distance / 45000)
        for ally in allies:
            ally_position = ally.position_ned_m + horizon * ally.velocity_ned_mps
            distance = float(np.linalg.norm(ally_position - future_position))
            score += 1 / (1 + distance / 1000)
        for missile_position in missile_positions:
            separation = float(np.linalg.norm(missile_position - future_position))
            score += 1 / (1 + separation / 15000)
        scores.append((option, score))
    eligible = [(option, score) for option, score in scores
                if not continuing or option in continuing]
    offset_maneuver = (
        nearest_enemy is not None and getattr(fighter, "maneuver_target_id", None)
        and any(option.startswith(("OFFSET_", "TURN_AGAINST_FIGHTER_"))
                for option, _ in eligible)
    )
    if offset_maneuver:
        closest_options = [
            option for option, _ in eligible
            if option.startswith(("OFFSET_", "TURN_AGAINST_FIGHTER_"))
        ]
        max_separation = max(
            separation for option, separation in nearest_separations
            if option in closest_options
        )
        tied = [option for option, separation in nearest_separations
                if option in closest_options and separation >= max_separation - 1e-9]
        if len(tied) == 1:
            return tied[0], tuple(scores)
        eligible = [(option, score) for option, score in eligible if option in tied]
    best_score = min(score for _, score in eligible)
    tied = [option for option, score in eligible if score <= best_score + 1e-9]
    previous = getattr(fighter, "control_actions", ()) or ()
    selected = next((option for option in tied if option in previous), tied[0])
    return selected, tuple(scores)
