import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from combat import Amraam, RadarTrack, aircraft_kinematics
from control import apply_actions
from decision import Doctrine, FighterDecision, range_phase
from environment import ScenarioEnvironment
from f16_tables import F16Tables
from geometry import choose_turn, engagement_angles
from main import build_fighter, build_scenario
from trim import trim_f16


class ImageParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16()

    def setUp(self):
        self.doctrine = Doctrine()

    def fighter(self, name="B1", side="Blue", north=0, east=0, heading=0):
        return build_fighter(name, side, "F-16 MAV", self.trim, north, east, heading, side)

    def track(self, east=0):
        position = np.array([30000., float(east), self.trim["state"][8]])
        distance = float(np.linalg.norm(position[:2]))
        return RadarTrack("R1", distance, np.array([30000., east, 0.]) / distance,
                          position, np.array([-250., 80., 0.]), 0., 0.)

    def test_state_role_distance_table_and_exact_boundaries(self):
        defaults = self.doctrine.defaults
        for role, minimum in (("F-16 MAV", 25000), ("F-16 UAV", 20000)):
            for state in ("ATTACK", "AUXILIARY"):
                for distance, expected in (
                        (45001, "BEYOND_PHASE_1"), (45000, "PHASE_3_4"),
                        (minimum, "PHASE_3_4"), (minimum - 1, "MINIMUM_DISTANCE")):
                    with self.subTest(role=role, state=state, distance=distance):
                        self.assertEqual(range_phase(distance, state, role, defaults), expected)
            for distance, expected in (
                    (55001, "BEYOND_PHASE_1"), (55000, "PHASE_1_2"),
                    (50000, "PHASE_2_3"), (45000, "PHASE_3_4"),
                    (minimum, "PHASE_3_4"), (minimum - 1, "MINIMUM_DISTANCE")):
                self.assertEqual(range_phase(distance, "DEFENSIVE_ATTACK", role, defaults), expected)

    def test_attack_20_to_80km_gap_is_removed(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 100
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        for index, distance in enumerate((80000, 70000, 60000, 45000, 30000, 21000)):
            track = self.track()
            track = RadarTrack(track.target_id, distance, track.line_of_sight_ned,
                               np.array([float(distance), 0, fighter.state[8]]),
                               track.target_velocity_ned_mps, 0., 0.)
            result = engine.update(fighter, [track], [], index)
            self.assertIsNotNone(result.rule_id)

    def test_scenario_separation_counts_and_fuel_units(self):
        fighters = build_scenario(self.trim, self.doctrine)
        blue = [f for f in fighters if f.side == "Blue"]
        red = [f for f in fighters if f.side == "Red"]
        self.assertEqual((len(blue), len(red)), (3, 4))
        self.assertEqual([fighter.identifier for fighter in blue], ["B_U1", "B_M", "B_U2"])
        self.assertEqual([fighter.identifier for fighter in red],
                         ["R_M1", "R_M2", "R_M3", "R_M4"])
        self.assertEqual(sum("MAV" in f.role for f in blue), 1)
        self.assertEqual(sum("UAV" in f.role for f in blue), 2)
        self.assertEqual(sum("MAV" in f.role for f in red), 4)
        self.assertEqual((blue[0].initial_state, red[0].initial_state), ("CRUISE", "ATTACK"))
        blue_center = np.mean([fighter.state[6:9] for fighter in blue], axis=0)
        red_center = np.mean([fighter.state[6:9] for fighter in red], axis=0)
        self.assertAlmostEqual(np.linalg.norm(red_center - blue_center), 150000)
        self.assertEqual(self.doctrine.data["simulation"]["awacs_detection_range_m"],
                         {"Blue": 150000, "Red": 150000})
        self.assertEqual(self.doctrine.defaults["post_threat_safety_s"], 10)
        fighter = blue[0]
        fighter.fuel_remaining_s = fighter.fuel_capacity_s * 1000 / fighter.fuel_capacity_lb
        _, events, _ = FighterDecision(self.doctrine).observe(fighter, [], [], 0)
        self.assertIn("FUEL_TOO_LOW", events)
        fighter.fuel_remaining_s += 1
        _, events, _ = FighterDecision(self.doctrine).observe(fighter, [], [], 1)
        self.assertNotIn("FUEL_TOO_LOW", events)

    def test_bingo_rtb_uses_side_specific_bases(self):
        fighters = build_scenario(self.trim, self.doctrine)
        env = ScenarioEnvironment(fighters, self.trim, doctrine=self.doctrine)
        for fighter in fighters:
            fighter.fuel_remaining_lb = 999.
        env.step()
        decisions = {identifier: result for _, identifier, result in env.last_decisions}
        for fighter in fighters:
            expected_north = -150000 if fighter.side == "Blue" else 150000
            np.testing.assert_array_equal(fighter.home_position_ned_m, [expected_north, 0, 0])
            self.assertEqual(decisions[fighter.identifier].rule_id, "R004")
            self.assertEqual(decisions[fighter.identifier].actions, ("RTB",))
            direction = -1 if fighter.side == "Blue" else 1
            self.assertGreater(direction * math.cos(fighter.heading_command_rad), 0)

    def test_scenario_objectives_use_surviving_red_arrival_at_blue_base(self):
        fighters = build_scenario(self.trim, self.doctrine)
        env = ScenarioEnvironment(fighters, self.trim, doctrine=self.doctrine)
        blue = [fighter for fighter in fighters if fighter.side == "Blue"]
        red = next(fighter for fighter in fighters if fighter.side == "Red")

        red.state[6:8] = [-139999., 0.]
        for fighter in blue:
            fighter.alive = False
        self.assertFalse(env.finished())

        red.state[6:8] = [-140000., 0.]
        self.assertTrue(env.finished())
        self.assertEqual(env.objective_result, "Red")
        self.assertEqual(env.objective_reason, "base_reached")

        red.alive = False
        self.assertEqual(env.objective_result, "Red")

    def test_red_elimination_or_timeout_completes_blue_objective(self):
        fighters = build_scenario(self.trim, self.doctrine)
        env = ScenarioEnvironment(fighters, self.trim, doctrine=self.doctrine)
        for fighter in fighters:
            if fighter.side == "Red":
                fighter.alive = False
        self.assertTrue(env.finished())
        self.assertEqual(env.objective_result, "Blue")
        self.assertEqual(env.objective_reason, "red_force_eliminated")

        env = ScenarioEnvironment(build_scenario(self.trim, self.doctrine), self.trim,
                                  doctrine=self.doctrine)
        env.finish_at_time_limit()
        self.assertEqual(env.objective_result, "Blue")
        self.assertEqual(env.objective_reason, "time_limit")

    def test_rtb_uses_configured_base_and_side_heading_at_base(self):
        self.doctrine.data["simulation"]["blue_base_position_ne_m"] = [-120000, -30000]
        self.doctrine.data["simulation"]["red_base_position_ne_m"] = [130000, 40000]
        for fighter in build_scenario(self.trim, self.doctrine):
            base = self.doctrine.data["simulation"][f"{fighter.side.lower()}_base_position_ne_m"]
            fighter.state[6:8] = [0., 0.]
            apply_actions(fighter, ("RTB",), [], self.trim, self.doctrine.defaults)
            self.assertAlmostEqual(fighter.heading_command_rad, math.atan2(base[1], base[0]))
            fighter.state[6:8] = base
            apply_actions(fighter, ("RTB",), [], self.trim, self.doctrine.defaults)
            self.assertAlmostEqual(math.cos(fighter.heading_command_rad),
                                   -1. if fighter.side == "Blue" else 1.)
        self.doctrine.data["simulation"]["red_base_position_ne_m"] = [math.nan, 0]
        with self.assertRaises(ValueError):
            build_scenario(self.trim, self.doctrine)

    def test_duplicate_assignment_does_not_duplicate_shot(self):
        blue1, blue2 = self.fighter(), self.fighter("B2", east=1000)
        blue1.initial_state = blue2.initial_state = "ATTACK"
        red = self.fighter("R1", "Red", north=30000, heading=math.pi)
        red.launcher.next_launch_time = 100
        env = ScenarioEnvironment([blue1, blue2, red], self.trim, doctrine=self.doctrine)
        self.assertTrue(all(f.assigned_target_id == "R1" for f in (blue1, blue2)))
        env.step()
        shots = [m for m in env.missiles if m.target_id == "R1"]
        self.assertEqual(len(shots), 1)
        shots[0].active = False
        blue1.launcher.next_launch_time = 100
        env.time_s = 5
        env.step()
        self.assertEqual(sum(m.active and m.target_id == "R1" for m in env.missiles), 1)

    def test_enemy_missile_does_not_block_friendly_shot(self):
        fighter = self.fighter()
        fighter.initial_state = "ATTACK"
        missile = SimpleNamespace(active=True, target_id="R1", launcher_id="enemy",
                                  launcher_side="Red")
        result = FighterDecision(self.doctrine, initial_state=fighter.initial_state).update(
            fighter, [self.track()], [missile], 0)
        self.assertTrue(result.fired)

    def test_bingo_fallback_target_does_not_authorize_launch(self):
        fighter = self.fighter()
        fighter.assignment_enabled = True
        fighter.assignment_is_fallback = True
        fighter.assigned_target_id = "R1"
        fighter.fuel_remaining_s = fighter.fuel_capacity_s * 900 / fighter.fuel_capacity_lb
        result = FighterDecision(self.doctrine).update(fighter, [self.track()], [], 0)
        self.assertFalse(result.fired)
        self.assertEqual(fighter.launcher.remaining, 6)

    def test_engagement_geometry_conventions(self):
        position, velocity = np.zeros(3), np.array([250., 0, 0])
        target = np.array([30000., 0, 0])
        self.assertEqual(engagement_angles(position, velocity, target, -velocity), (180., 180., 0.))
        self.assertEqual(engagement_angles(position, velocity, target, velocity), (0., 0., 0.))
        self.assertEqual(engagement_angles(position, np.array([0., 1., 0.]), target, velocity),
                         (0., 90., 90.))

    def test_choose_turn_selects_minimum_risk_and_mirrors(self):
        options = ["OFFSET_RIGHT_30", "OFFSET_LEFT_30"]
        track = self.track(east=8000)
        selected, scores = choose_turn(options, self.fighter(), track, self.doctrine.defaults)
        self.assertEqual(dict(scores)[selected], min(dict(scores).values()))
        mirrored = RadarTrack(track.target_id, track.range_m,
                              track.line_of_sight_ned * [1, -1, 1],
                              track.target_position_ned_m * [1, -1, 1],
                              track.target_velocity_ned_mps * [1, -1, 1], 0., 0.)
        opposite, _ = choose_turn(options, self.fighter(), mirrored, self.doctrine.defaults)
        self.assertNotEqual(selected, opposite)

    def test_terrain_and_swept_aircraft_collisions(self):
        blue, red = self.fighter(north=-20), self.fighter("R1", "Red", north=20, heading=math.pi)
        env = ScenarioEnvironment([blue, red], self.trim)
        for fighter in env.fighters:
            fighter.launcher.next_launch_time = 100

        def crossing(_derivative, _time, state, _dt, _controls):
            state = state.copy()
            state[6] += 800 * _dt * aircraft_kinematics("test", state).forward_ned[0]
            return state

        with patch("environment.rk4_step", side_effect=crossing):
            env.step()
        self.assertTrue(all(not f.alive for f in env.fighters))
        blue = self.fighter(north=-20)
        wingman = self.fighter("B2", "Blue", north=20, heading=math.pi)
        env = ScenarioEnvironment([blue, wingman], self.trim)
        for fighter in env.fighters:
            fighter.launcher.next_launch_time = 100
        with patch("environment.rk4_step", side_effect=crossing):
            env.step()
        self.assertTrue(all(f.alive for f in env.fighters))

        blue, red = self.fighter(), self.fighter("R1", "Red", north=100000, heading=math.pi)
        blue.state[8] = -10
        env = ScenarioEnvironment([blue, red], self.trim)
        env.step()
        self.assertFalse(blue.alive)

    def test_missile_hit_destroys_target_and_ends_other_inbound_missiles(self):
        blue = self.fighter("B_U2")
        red = self.fighter("R_M2", "Red", north=1000, heading=math.pi)
        env = ScenarioEnvironment([blue, red], self.trim, doctrine=self.doctrine)
        for fighter in env.fighters:
            fighter.launcher.next_launch_time = 100
        launcher = aircraft_kinematics(red.identifier, red.state)
        target = aircraft_kinematics(blue.identifier, blue.state)
        hit = Amraam("hit", red.identifier, blue.identifier, launcher, target, 0)
        hit.position_ned_m = target.position_ned_m + np.array([10., 0., 0.])
        hit.velocity_ned_mps = np.array([-300., 0., 0.])
        other = Amraam("other", red.identifier, blue.identifier, launcher, target, 0)
        env.missiles.extend([hit, other])
        with patch("environment.rk4_step", side_effect=lambda _, __, state, ___, ____: state.copy()):
            notifications = env.step()
        self.assertEqual(hit.mode, "hit")
        self.assertFalse(blue.alive)
        self.assertIn("destroyed B_U2", " ".join(notifications))
        self.assertEqual(other.mode, "target_lost")
        self.assertFalse(other.active)
        self.assertNotIn("B_U2", env.kinematics)

    def test_maneuver_burns_more_fuel_than_level_flight(self):
        level = self.fighter("B1")
        turning = self.fighter("B2", east=1000)
        red = self.fighter("R1", "Red", north=150000, heading=math.pi)
        env = ScenarioEnvironment([level, turning, red], self.trim, doctrine=self.doctrine)
        turning.heading_command_rad = math.pi / 2
        with patch.object(level.decision, "update", return_value=None), \
                patch.object(turning.decision, "update", return_value=None), \
                patch.object(red.decision, "update", return_value=None):
            for _ in range(200):
                env.step()
        self.assertLess(turning.fuel_remaining_lb, level.fuel_remaining_lb - 1)
        self.assertLess(level.fuel_remaining_lb, 7000)
        teammate = next(item for item in level.observation.sff if item.identifier == "B2")
        self.assertAlmostEqual(teammate.fuel_remaining_lb, turning.fuel_remaining_lb)

    def test_fuel_exhaustion_splits_substep_and_disables_thrust(self):
        fighter = self.fighter()
        env = ScenarioEnvironment([fighter], self.trim, doctrine=self.doctrine)
        fighter.fuel_remaining_lb = F16Tables.fuel_flow_lb_per_s(F16Tables.mil_throttle) * .002
        steps = []

        def controls(aircraft, trim):
            return np.array([0., 0., 0., F16Tables.mil_throttle if aircraft.fuel_remaining_lb > 0 else 0.])

        def integrate(derivative, time, state, dt, command):
            steps.append((dt, command[3]))
            return state.copy()

        with patch.object(fighter.decision, "update", return_value=None), \
                patch("environment.fighter_controls", side_effect=controls), \
                patch("environment.rk4_step", side_effect=integrate):
            env.step()
        self.assertAlmostEqual(steps[0][0], .002)
        self.assertEqual(steps[0][1], F16Tables.mil_throttle)
        self.assertTrue(all(throttle == 0 for _, throttle in steps[1:]))
        self.assertAlmostEqual(sum(dt for dt, _ in steps), env.dt)
        self.assertEqual(fighter.fuel_remaining_lb, 0)
        self.assertEqual(fighter.fuel_remaining_s, 0)

    def test_fuel_flow_increases_with_throttle_and_afterburner(self):
        flows = [F16Tables.fuel_flow_lb_per_s(throttle)
                 for throttle in (0., .3, F16Tables.mil_throttle, 1.)]
        self.assertGreater(flows[0], 0.)
        self.assertTrue(all(a < b for a, b in zip(flows, flows[1:])))
        self.assertEqual(F16Tables.fuel_flow_lb_per_s(-1), flows[0])
        self.assertEqual(F16Tables.fuel_flow_lb_per_s(2), flows[-1])
        with self.assertRaises(ValueError):
            F16Tables.fuel_flow_lb_per_s(math.nan)

    def test_current_mil_fuel_bound_exceeds_fifteen_minutes_to_bingo(self):
        config = self.doctrine.data["simulation"]
        cruise_flow = F16Tables.fuel_flow_lb_per_s(self.trim["throttle"]) * 3600
        mil_flow = F16Tables.fuel_flow_lb_per_s(F16Tables.mil_throttle) * 3600
        self.assertAlmostEqual(cruise_flow, 3062, delta=10)
        self.assertAlmostEqual(mil_flow, 14168, delta=10)
        remaining_after_15_min = config["initial_fuel_lb"] - mil_flow * .25
        self.assertGreater(remaining_after_15_min, config["fuel_bingo_lb"])


if __name__ == "__main__":
    unittest.main()
