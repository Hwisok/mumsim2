import csv
import math
from pathlib import Path

import numpy as np

from control import command_heading, fighter_controls, wrap_pi
from decision import Doctrine
from environment import (
    AWACS_UPDATE_PERIOD_S, AWACS_POSITION_ERROR_M, AWACS_VELOCITY_ERROR_MPS,
    MAX_SCENARIO_TIME_S, FUEL_ENDURANCE_S, ScenarioFighter, ScenarioEnvironment,
    active_track_count, update_awacs_estimates,
)
from frames import euler_from_quat, quat_normalize
from tacview import TacviewExporter
from trim import trim_f16


M_TO_FT = 3.280839895
MPS_TO_KT = 1.943844492
FT_TO_M = 0.3048

def ned_to_lla(x_north_m, y_east_m, z_down_m, lat0, lon0):
    lat = lat0 + x_north_m / 111_320.0
    lon = lon0 + y_east_m / (111_320.0 * math.cos(math.radians(lat0)))
    return lat, lon, -z_down_m


def heading_quaternion(pitch_rad, yaw_rad):
    half_pitch = pitch_rad / 2.0
    half_yaw = yaw_rad / 2.0
    return quat_normalize(np.array([
        math.cos(half_pitch) * math.cos(half_yaw),
        -math.sin(half_pitch) * math.sin(half_yaw),
        math.sin(half_pitch) * math.cos(half_yaw),
        math.cos(half_pitch) * math.sin(half_yaw),
    ]))


def build_fighter(identifier, side, role, trim, north_m, east_m, heading_rad, color,
                  initial_state="CRUISE"):
    state = trim["state"].copy()
    state[6] = north_m
    state[7] = east_m
    state[9:13] = heading_quaternion(trim["theta_rad"], heading_rad)
    return ScenarioFighter(
        identifier=identifier,
        side=side,
        role=role,
        state=state,
        color=color,
        initial_state=initial_state,
        heading_command_rad=heading_rad,
    )


def export_fighter(exporter, object_id, fighter, lat0, lon0):
    u, v, w, _, _, _, north, east, down, q0, q1, q2, q3 = fighter.state
    lat, lon, altitude_m = ned_to_lla(north, east, down, lat0, lon0)
    phi, theta, psi = euler_from_quat([q0, q1, q2, q3])
    exporter.update_object(
        object_id,
        lon,
        lat,
        altitude_m,
        math.degrees(phi),
        math.degrees(theta),
        math.degrees(psi) % 360.0,
        speed_kt=math.sqrt(u * u + v * v + w * w) * MPS_TO_KT,
        name="MiG-29" if fighter.side == "Red" else (
            "B-2" if fighter.role.endswith("UAV") else "F-16"),
        type_name="Air+FixedWing",
        color=fighter.color,
        callsign="B-MAV" if fighter.identifier == "B_M" else fighter.identifier.replace("_", "-"),
    )


def export_missile(exporter, object_id, missile, lat0, lon0):
    lat, lon, altitude_m = ned_to_lla(*missile.position_ned_m, lat0, lon0)
    horizontal_speed = math.hypot(missile.velocity_ned_mps[0], missile.velocity_ned_mps[1])
    exporter.update_object(
        object_id,
        lon,
        lat,
        altitude_m,
        0.0,
        math.degrees(math.atan2(-missile.velocity_ned_mps[2], max(horizontal_speed, 1e-6))),
        math.degrees(math.atan2(missile.velocity_ned_mps[1], missile.velocity_ned_mps[0])) % 360.0,
        speed_kt=float(np.linalg.norm(missile.velocity_ned_mps)) * MPS_TO_KT,
        name=f"{missile.launcher_id}_{missile.identifier.rsplit('-', 1)[-1]}",
        type_name="Weapon+Missile",
        color="Blue" if missile.launcher_id.startswith("B") else "Red",
    )


class DecisionTrace:
    fields = (
        "time_mmss", "fighter", "previous_state", "state", "matched_rules", "selected_rule",
        "previous_actions", "actions", "target", "assessment_target", "guidance_target", "guidance_missiles",
        "fired", "launched_missile", "launch_guidance_provider",
        "events", "conditions", "g_fire", "g_left", "g_track", "d_value_m",
        "heading_command_deg", "altitude_command_m", "speed_command_mps", "actual_heading_deg",
        "aspect_angle_deg", "heading_cross_angle_deg", "antenna_train_angle_deg", "turn_scores",
        "fuel_remaining_lb", "assessment_range_m", "intercept_predicted", "g_guidance",
    )

    def __init__(self, stream):
        self.writer = csv.DictWriter(stream, fieldnames=self.fields)
        self.writer.writeheader()
        self.previous = {}

    def record(self, time_s, fighter, decision):
        assessment = decision.assessment
        selected = decision.rule_id or "UNMATCHED"
        actions = ";".join(decision.actions)
        minutes, seconds = divmod(int(time_s), 60)
        row = {
            "time_mmss": f"{minutes:02d}:{seconds:02d}",
            "fighter": fighter.identifier,
            "previous_state": decision.previous_state,
            "state": decision.state,
            "matched_rules": ";".join(decision.matched_rule_ids),
            "selected_rule": selected,
            "previous_actions": ";".join(decision.previous_actions),
            "actions": actions,
            "target": decision.assigned_target_id or "",
            "assessment_target": decision.assessment_target_id or "",
            "guidance_target": getattr(decision, "guidance_target_id", None) or "",
            "guidance_missiles": ";".join(decision.guidance_missile_ids),
            "fired": decision.fired,
            "launched_missile": decision.launched_missile_id or "",
            "launch_guidance_provider": getattr(decision, "launch_guidance_provider_id", None) or "",
            "events": ";".join(sorted(decision.events)),
            "conditions": ";".join(sorted(decision.conditions)),
            "g_fire": assessment.g_fire,
            "g_left": assessment.g_left,
            "g_track": assessment.g_track,
            "g_guidance": assessment.g_guidance if assessment.g_guidance is not None else "",
            "d_value_m": assessment.d_value_m,
            "heading_command_deg": math.degrees(fighter.heading_command_rad),
            "altitude_command_m": fighter.altitude_command_m,
            "speed_command_mps": fighter.speed_command_mps,
            "actual_heading_deg": math.degrees(euler_from_quat(fighter.state[9:13])[2]),
            "aspect_angle_deg": decision.engagement_angles_deg[0] if decision.engagement_angles_deg else "",
            "heading_cross_angle_deg": decision.engagement_angles_deg[1] if decision.engagement_angles_deg else "",
            "antenna_train_angle_deg": decision.engagement_angles_deg[2] if decision.engagement_angles_deg else "",
            "turn_scores": ";".join(f"{action}:{score:.6f}" for action, score in decision.turn_scores),
            "fuel_remaining_lb": fighter.fuel_remaining_lb,
            "assessment_range_m": (
                decision.assessment_range_m if decision.assessment_range_m is not None else ""),
            "intercept_predicted": (
                decision.intercept_predicted if decision.intercept_predicted is not None else ""),
        }
        self.writer.writerow(row)
        signature = (decision.state, selected, actions)
        changed = self.previous.get(fighter.identifier) != signature
        self.previous[fighter.identifier] = signature
        if changed:
            return (
                f"{time_s:6.1f}s {fighter.identifier} SECA "
                f"{decision.previous_state}->{decision.state} rule={selected} "
                f"actions={actions or 'HOLD'} target={row['target'] or '-'}"
            )
        return None


def build_scenario(trim, doctrine=None):
    config = (doctrine or Doctrine()).data["simulation"]
    half = config["initial_separation_m"] / 2
    fighters = []
    for side, count, north, heading in (
            ("Blue", config["blue_count"], -half, 0.),
            ("Red", config["red_count"], half, math.pi)):
        base = np.asarray(config[f"{side.lower()}_base_position_ne_m"], dtype=float)
        if base.shape != (2,) or not np.isfinite(base).all():
            raise ValueError(f"{side} base position must contain finite north/east coordinates")
        role_config = config.get(f"{side.lower()}_roles")
        if role_config is not None and len(role_config) != count:
            raise ValueError(f"{side} role count must match {side.lower()}_count")
        role_config = role_config or [
            "UAV" if side == "Blue" and index != count // 2 else "MAV"
            for index in range(count)
        ]
        if any(role not in ("MAV", "UAV") for role in role_config):
            raise ValueError(f"Unsupported role in {side} scenario")
        uav_index = 0
        mav_index = 0
        mav_count = role_config.count("MAV")
        offsets = [0.] if count == 1 else np.linspace(-5000, 5000, count)
        for index, offset in enumerate(offsets):
            role = role_config[index]
            if role == "MAV":
                mav_index += 1
                identifier = (
                    f"{side[0]}_M{mav_index}" if mav_count > 1 else f"{side[0]}_M"
                )
            else:
                uav_index += 1
                identifier = f"{side[0]}_U{uav_index}"
            fighter = build_fighter(identifier, side, f"F-16 {role}",
                                    trim, north, offset, heading, side,
                                    config.get(f"{side.lower()}_initial_state", "CRUISE"))
            fighter.home_position_ned_m = np.array([base[0], base[1], 0.])
            fighter.home_heading_rad = math.pi if side == "Blue" else 0.
            fighters.append(fighter)
    return fighters


def main(max_time_s=None, output_path="output.txt.acmi", decision_log_path=None):
    doctrine = Doctrine()
    config = doctrine.data["simulation"]
    max_time_s = config["duration_s"] if max_time_s is None else max_time_s
    trim = trim_f16(alt_ft=30_000.0, mach=0.9)
    if not trim["success"]:
        raise RuntimeError(f"F-16 trim failed: {trim['message']}")
    fighters = build_scenario(trim, doctrine)

    exporter = TacviewExporter()
    exporter.add_header(
        f"MUMSIM {config['blue_count']}v{config['red_count']} AWACS Engagement")
    lat0, lon0 = 37.0, 127.0
    environment = ScenarioEnvironment(fighters, trim, doctrine=doctrine)
    decision_log_path = decision_log_path or f"{output_path}.decisions.csv"
    by_id = {fighter.identifier: fighter for fighter in fighters}
    tacview_ids = {fighter.identifier: f"{100 + index}"
                   for index, fighter in enumerate(fighters)}
    with Path(decision_log_path).open("w", encoding="utf-8", newline="") as stream:
        trace = DecisionTrace(stream)
        while (environment.time_s + environment.dt <= max_time_s + 1e-9 and
               not environment.finished()):
            for notification in environment.step():
                print(notification)
            for time_s, fighter_id, decision in environment.last_decisions:
                notification = trace.record(time_s, by_id[fighter_id], decision)
                if notification:
                    print(notification)
            exporter.begin_frame(environment.time_s)
            for fighter in fighters:
                if fighter.alive:
                    export_fighter(exporter, tacview_ids[fighter.identifier], fighter, lat0, lon0)
            for fighter in fighters:
                if fighter.alive:
                    target = by_id.get(fighter.radar.hard_lock_target_id)
                    target_id = (
                        tacview_ids[target.identifier]
                        if target is not None and target.alive else None
                    )
                    exporter.update_locked_target(tacview_ids[fighter.identifier], target_id)
            for fighter in fighters:
                if not fighter.alive:
                    exporter.remove_object(tacview_ids[fighter.identifier])
            for index, missile in enumerate(environment.missiles):
                if missile.active:
                    export_missile(exporter, f"{300 + index}", missile, lat0, lon0)
                elif not missile.active:
                    exporter.remove_object(f"{300 + index}")

            if environment.finished():
                print(f"{environment.time_s:6.1f}s engagement ended")
                break
    environment.finish_at_time_limit()
    if environment.objective_result == "Red":
        print("Red objective achieved: a surviving fighter reached the Blue base.")
    elif environment.objective_reason == "red_force_eliminated":
        print("Blue objective achieved: the Red force was eliminated.")
    else:
        print("Blue objective achieved: Red did not reach the Blue base before time expired.")
    exporter.write(output_path)
    print(f"Saved {output_path}")
    print(f"Saved {decision_log_path}")
    return environment


if __name__ == "__main__":
    main()
