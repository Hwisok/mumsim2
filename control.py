"""Bounded doctrine setpoints feeding the original trim-based flight controller."""

import math
import numpy as np

from frames import euler_from_quat, quat_to_dcm
from f16_tables import F16Tables as P


G = 9.80665
KNOT_MPS = 0.514444
INSTANTANEOUS_ACTIONS = frozenset((
    "MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT",
    "EMERGENCY_RIGHT_OFFSET_DESCEND", "EMERGENCY_LEFT_OFFSET_DESCEND",
))
OUT_ACTIONS = frozenset((
    "TURN_AGAINST_FIGHTER", "TURN_AGAINST_FIGHTER_RIGHT",
    "TURN_AGAINST_FIGHTER_LEFT", "TURN_AGAINST_MISSILE",
    "U_TURN", "F_POLE",
))
DIRECTIONAL_ACTIONS = OUT_ACTIONS | frozenset((
    "TURN_AGAINST_FIGHTER_RIGHT", "TURN_AGAINST_FIGHTER_LEFT",
    "OFFSET_RIGHT_30", "OFFSET_LEFT_30", "OFFSET_RIGHT_45", "OFFSET_LEFT_45",
    "MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT",
    "EMERGENCY_RIGHT_OFFSET_DESCEND", "EMERGENCY_LEFT_OFFSET_DESCEND",
    "TURN_90",
))


def calibrated_airspeed_knots(state, altitude_m=None):
    """Compressible pitot CAS using the simulation's approximate atmosphere.

    Accept a fighter state, or (true airspeed m/s, altitude m). Includes the
    Rayleigh-pitot shock relation above Mach 1; this is not equivalent airspeed.
    """
    if altitude_m is None:
        speed = float(np.linalg.norm(state[:3]))
        altitude_m = -float(state[8])
    else:
        speed = float(state)
    gamma = 1.4

    def impact_ratio(mach):
        if mach <= 1:
            return (1 + .2 * mach * mach) ** 3.5 - 1
        return ((1.2 * mach * mach) ** 3.5
                * (2.4 / (2.8 * mach * mach - .4)) ** 2.5 - 1)

    a0 = P.speed_of_sound(0)
    pressure = P.rho(altitude_m) * P.speed_of_sound(altitude_m) ** 2 / gamma
    p0 = P.rho(0) * a0 * a0 / gamma
    ratio = pressure / p0 * impact_ratio(max(0., P.mach(speed, altitude_m)))
    if ratio <= impact_ratio(1):
        calibrated_mach = math.sqrt(max(0., 5 * ((ratio + 1) ** (2 / 7) - 1)))
    else:
        lo, hi = 1., 2.
        while impact_ratio(hi) < ratio:
            hi *= 2
        for _ in range(50):
            mid = .5 * (lo + hi)
            if impact_ratio(mid) < ratio:
                lo = mid
            else:
                hi = mid
        calibrated_mach = .5 * (lo + hi)
    return calibrated_mach * a0 / KNOT_MPS


def turn_load_limits(state):
    """Return (MIL sustained g, instantaneous g) from this model, not charts.

    Sustained means level-turn thrust required <= assumed constant dry thrust. Both limits
    use the existing CL/alpha cap and 9-g structure; values below 1 are retained
    (level flight is then unavailable). No altitude-dependent engine deck exists.
    """
    speed = float(np.linalg.norm(state[:3]))
    altitude = -float(state[8])
    mach = P.mach(speed, altitude)
    qs = min(.5 * P.rho(altitude) * speed * speed, 200000.) * P.S
    if qs <= 1e-9:
        return 0., 0.
    cl_max = P.cl(math.radians(P.max_aoa_deg), mach)
    instantaneous = min(P.max_g, qs * cl_max / (P.mass_kg * G))
    # Fighter6DOF applies lift along body -z, not wind -z. Its lift therefore
    # removes L*sin(alpha) from airspeed; include that work as well as the polar
    # drag, otherwise a nominally "sustained" turn rapidly loses energy.
    slope_factor = max(.75, 1 - .25 * max(mach - .8, 0) / .4)
    lo, hi = 0., min(cl_max, instantaneous * P.mass_kg * G / qs)
    for _ in range(35):
        cl = .5 * (lo + hi)
        alpha = math.radians((cl / slope_factor - .2) / .095)
        thrust_required = qs * (P.cd(cl, mach) + cl * math.tan(alpha))
        if thrust_required <= P.mil_thrust_n:
            lo = cl
        else:
            hi = cl
    sustained = qs * lo / (P.mass_kg * G)
    return sustained, instantaneous


def wrap_pi(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def turn_heading_error(heading, yaw, action=None):
    difference = heading - yaw
    if action == "TURN_AGAINST_FIGHTER_RIGHT":
        return difference % (2 * math.pi)
    if action == "TURN_AGAINST_FIGHTER_LEFT":
        return -((-difference) % (2 * math.pi))
    return wrap_pi(difference)


def target_heading(fighter, tracks, *, prefer_maneuver=False):
    maneuver_id = getattr(fighter, "maneuver_target_id", None)
    guidance_id = getattr(fighter, "guidance_target_id", None)
    observation = getattr(fighter, "observation", None)
    if maneuver_id is not None and observation is not None and (prefer_maneuver or guidance_id is None):
        maneuver_target = next(
            (enemy for enemy in observation.sef if enemy.identifier == maneuver_id), None)
        if maneuver_target is not None:
            relative = maneuver_target.position_ned_m - fighter.state[6:9]
            return math.atan2(relative[1], relative[0])
    assigned_id = getattr(fighter, "assigned_target_id", None)
    selected_id = guidance_id or assigned_id
    selected_track = next((track for track in tracks if track.target_id == selected_id), None)
    if selected_track is not None:
        position = selected_track.target_position_ned_m
    elif selected_id in fighter.awacs_estimates:
        position = fighter.awacs_estimates[selected_id][0]
    elif selected_id is not None:
        return fighter.heading_command_rad
    elif tracks:
        position = min(tracks, key=lambda track: (track.range_m, track.target_id)).target_position_ned_m
    elif fighter.awacs_estimates:
        position = min((p for p, _ in fighter.awacs_estimates.values()),
                       key=lambda p: np.linalg.norm(p[:2] - fighter.state[6:8]))
    else:
        return fighter.heading_command_rad
    relative = position - fighter.state[6:9]
    return math.atan2(relative[1], relative[0])


def command_heading(fighter, tracks):
    fighter.heading_command_rad = target_heading(fighter, tracks)


def turn_in_progress(fighter):
    """A committed turn finishes only after heading capture and bank recovery."""
    heading = getattr(fighter, "turn_heading_rad", None)
    if heading is None:
        return False
    roll, _, yaw = euler_from_quat(fighter.state[9:13])
    error = turn_heading_error(heading, yaw, getattr(fighter, "turn_action", None))
    return (abs(error) > math.radians(3)
            or abs(roll) > math.radians(5))


def missile_warning_contacts(fighter):
    observation = getattr(fighter, "observation", None)
    if observation is not None:
        own = observation.own
        warnings = []
        for warning in observation.sem:
            elevation, azimuth = warning.elevation_rad, warning.azimuth_rad
            direction = own.body_to_ned @ np.array([
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                -math.sin(elevation),
            ])
            warnings.append((
                warning.missile_id, warning.distance_m,
                math.atan2(direction[1], direction[0]),
                own.position_ned_m + warning.distance_m * direction,
                direction,
            ))
        return tuple(warnings)

    position = fighter.state[6:9]
    return tuple(
        (alert.get("missile_id"), alert["range_m"],
         math.atan2(-alert["direction_ned"][1], -alert["direction_ned"][0]),
         position - alert["range_m"] * alert["direction_ned"],
         -alert["direction_ned"])
        for alert in getattr(getattr(fighter, "mws", None), "alerts", ())
    )


def apply_actions(fighter, actions, tracks, trim, defaults):
    """Offsets reference observations/entry anchors, never the previous command."""
    movement = tuple(action for action in actions
                     if action not in ("LAUNCH", "LAUNCH_OPTIONAL",
                                       "TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"))
    turn_action = next((action for action in movement if action in DIRECTIONAL_ACTIONS), None)
    hold_turn = (turn_action is not None
                 and turn_action == getattr(fighter, "turn_action", None)
                 and turn_in_progress(fighter))
    if not hold_turn:
        fighter.turn_action = None
        fighter.turn_heading_rad = None
    if movement != fighter.control_actions:
        fighter.control_anchor = (
            euler_from_quat(fighter.state[9:13])[2],
            -fighter.state[8],
            float(np.linalg.norm(fighter.state[:3])),
        )
        fighter.control_actions = movement
    heading, altitude, speed = fighter.control_anchor
    bearing = target_heading(
        fighter, tracks,
        prefer_maneuver=any(action.startswith("TURN_AGAINST_FIGHTER") for action in movement),
    )
    warning = min(missile_warning_contacts(fighter), key=lambda item: item[1], default=None)
    threat_bearing = warning[2] if warning is not None else bearing
    altitude_command = float(-trim["state"][8])
    speed_command = float(trim["V_target_mps"])
    for action in movement:
        if action == "TRACK":
            heading = bearing
        elif action == "TRACK_ENEMY":
            heading = bearing
        elif action == "U_TURN":
            heading = bearing + math.pi
            altitude_command = altitude - defaults["altitude_step_m"]
        elif action == "F_POLE":
            heading = bearing + math.pi
        elif action == "TURN_90":
            heading = bearing + math.pi / 2
        elif action in ("TURN_AGAINST_FIGHTER", "TURN_AGAINST_FIGHTER_RIGHT",
                        "TURN_AGAINST_FIGHTER_LEFT"):
            heading = bearing + math.pi
            altitude_command = altitude - defaults["altitude_step_m"]
        elif action.startswith("OFFSET_"):
            _, side, degrees = action.split("_")
            heading = bearing + math.radians(float(degrees)) * (1 if side == "RIGHT" else -1)
        elif action in ("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT"):
            heading = threat_bearing + math.radians(defaults["missile_break_deg"]) * (1 if action.endswith("RIGHT") else -1)
        elif action == "TURN_AGAINST_MISSILE":
            heading = threat_bearing + math.pi
            altitude_command = altitude - defaults["altitude_step_m"]
        elif action in ("EMERGENCY_RIGHT_OFFSET_DESCEND", "EMERGENCY_LEFT_OFFSET_DESCEND"):
            heading = bearing + math.radians(defaults["emergency_offset_deg"]) * (1 if "RIGHT" in action else -1)
            altitude_command = altitude - defaults["altitude_step_m"]
        elif action == "CLIMB":
            altitude_command = altitude + defaults["altitude_step_m"]
        elif action == "DESCEND":
            altitude_command = altitude - defaults["altitude_step_m"]
        elif action == "ACCELERATE":
            speed_command = speed + defaults["speed_step_mps"]
        elif action == "CIRCLE":
            # A moving own-heading reference is intentional only for continuous circling.
            heading = euler_from_quat(fighter.state[9:13])[2] + math.radians(defaults["circle_heading_step_deg"])
        elif action == "RTB":
            delta = fighter.home_position_ned_m[:2] - fighter.state[6:8]
            heading = math.atan2(delta[1], delta[0]) if np.linalg.norm(delta) > 1 else fighter.home_heading_rad
        elif action != "FLY_STRAIGHT":
            raise ValueError(f"Unimplemented doctrine action: {action}")
    if turn_action is not None:
        if hold_turn:
            heading = fighter.turn_heading_rad
        else:
            fighter.turn_action = turn_action
            fighter.turn_heading_rad = wrap_pi(heading)
    fighter.heading_command_rad = wrap_pi(heading)
    fighter.minimum_altitude_m = defaults["minimum_altitude_m"]
    fighter.recovery_altitude_step_m = defaults.get("altitude_step_m", 1000.)
    if calibrated_airspeed_knots(fighter.state) <= 300:
        altitude_command = min(altitude_command, altitude - fighter.recovery_altitude_step_m)
    fighter.altitude_command_m = float(np.clip(altitude_command, defaults["minimum_altitude_m"], defaults["maximum_altitude_m"]))
    minimum_speed = (defaults["minimum_speed_mach"] * P.speed_of_sound(-fighter.state[8])
                     if "minimum_speed_mach" in defaults else defaults["minimum_speed_mps"])
    fighter.speed_command_mps = float(np.clip(speed_command, minimum_speed, defaults["maximum_speed_mps"]))


def fighter_controls(fighter, trim):
    u, v, w, p, q_rate, r, _, _, z_down, q0, q1, q2, q3 = fighter.state
    phi, theta, psi = euler_from_quat([q0, q1, q2, q3])
    speed_mps = max(math.sqrt(u * u + v * v + w * w), 1e-6)
    sustained_g, instantaneous_g = turn_load_limits(fighter.state)
    emergency = bool(INSTANTANEOUS_ACTIONS.intersection(getattr(fighter, "control_actions", ()) or ()))
    limit = instantaneous_g if emergency else sustained_g
    # Leave a small pull-up reserve instead of demanding the entire envelope
    # merely to hold altitude; vertical recovery always takes priority.
    out_maneuver = bool(OUT_ACTIONS.intersection(
        getattr(fighter, "control_actions", ()) or ()))
    bank_load = limit if out_maneuver else .92 * limit
    bank_limit = math.acos(1 / bank_load) if bank_load > 1 else 0.
    heading_error = turn_heading_error(
        fighter.heading_command_rad, psi, getattr(fighter, "turn_action", None))
    bank_command = np.clip(1.8 * heading_error, -bank_limit, bank_limit)
    beta = math.asin(np.clip(v / speed_mps, -1, 1))
    altitude = -z_down
    altitude_target = fighter.altitude_command_m if fighter.altitude_command_m is not None else -trim["state"][8]
    minimum_altitude = getattr(fighter, "minimum_altitude_m", 500.)
    recovering = calibrated_airspeed_knots(fighter.state) <= 300
    if recovering:
        altitude_target = min(altitude_target, max(minimum_altitude, altitude - getattr(
            fighter, "recovery_altitude_step_m", 1000.)))
    altitude_target = max(minimum_altitude, altitude_target)
    velocity_ned = quat_to_dcm([q0, q1, q2, q3]) @ np.array([u, v, w])
    gamma = math.asin(np.clip(-velocity_ned[2] / speed_mps, -1., 1.))
    floor_recovery = (velocity_ned[2] > 0
                      and altitude - minimum_altitude < max(100., 8 * velocity_ned[2]))
    gamma_command = np.clip(.0004 * (altitude_target - altitude), math.radians(-10), math.radians(10))
    vertical_g = math.cos(gamma) + .15 * speed_mps / G * (gamma_command - gamma)
    if out_maneuver and limit > 0:
        bank_limit = math.acos(float(np.clip(vertical_g / limit, 0., 1.)))
        bank_command = np.clip(1.8 * heading_error,
                               -bank_limit, bank_limit)
    if floor_recovery:
        bank_command = 0.
    load_command = np.clip(vertical_g / max(math.cos(phi), .1), 0., limit)
    mach = P.mach(speed_mps, altitude)
    qs = min(.5 * P.rho(altitude) * speed_mps ** 2, 200000.) * P.S
    cl_command = load_command * P.mass_kg * G / max(qs, 1e-9)
    lift_slope_factor = max(.75, 1 - .25 * max(mach - .8, 0) / .4)
    alpha_command = min(math.radians(P.max_aoa_deg),
                        math.radians((cl_command / lift_slope_factor - .2) / .095))
    alpha = math.atan2(w, u)
    cl = P.cl(alpha, mach)
    drag = qs * P.cd(cl, mach)
    target_speed = fighter.speed_command_mps if fighter.speed_command_mps is not None else trim["V_target_mps"]
    thrust_needed = drag + qs * cl * math.tan(alpha) + P.mass_kg * G * math.sin(gamma) / max(math.cos(alpha), .1)
    throttle = np.clip(thrust_needed / P.max_thrust_n + .003 * (target_speed - speed_mps),
                       0, P.mil_throttle) if fighter.fuel_remaining_s > 0 else 0.
    if recovering and fighter.fuel_remaining_s > 0:
        throttle = P.mil_throttle

    # Track alpha/load, not just bank: body-axis force and moment inversion uses
    # the same simple equations as Fighter6DOF. Rate damping avoids the original
    # high-qbar pitch oscillation when commanding large load changes.
    gravity_body = quat_to_dcm([q0, q1, q2, q3]).T @ np.array([0., 0., G])
    fx = (throttle * P.max_thrust_n - drag) / P.mass_kg + gravity_body[0]
    fz = -qs * cl / P.mass_kg + gravity_body[2]
    natural_alpha_rate = (u * (p * v + fz) - w * (r * v + fx)) / max(u * u + w * w, 1.)
    q_command = np.clip(2. * (alpha_command - alpha) - natural_alpha_rate, -.8, .8)
    qdot = 5. * (q_command - q_rate)
    cm_command = (P.Iy * qdot - (P.Iz - P.Ix) * p * r) / max(qs * P.cbar, 1.)
    elevator_deg = (-.05 - .006 * math.degrees(alpha) - .15 * q_rate - cm_command) / .020
    elevator = np.clip(math.radians(elevator_deg), math.radians(-25), math.radians(25))
    p_command = np.clip(1.5 * wrap_pi(bank_command - phi), -1., 1.)
    roll_moment = (P.Ix * 5. * (p_command - p) - (P.Iy - P.Iz) * q_rate * r) / max(qs * P.b, 1.)
    aileron = np.clip((roll_moment + .08 * beta + .10 * p) / .08,
                      math.radians(-25), math.radians(25))
    r_command = G * math.sin(phi) / speed_mps + 1.5 * beta
    yaw_moment = (P.Iz * 4. * (r_command - r) - (P.Ix - P.Iy) * p * q_rate) / max(qs * P.b, 1.)
    rudder = np.clip((.12 * beta - .08 * r - yaw_moment) / .06,
                     math.radians(-20), math.radians(20))
    return np.array([elevator, aileron, rudder, throttle], dtype=float)
