import csv
import io
import math
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from combat import LaunchAssessment, RadarTrack
from control import apply_actions, fighter_controls, target_heading, turn_in_progress, wrap_pi
from decision import Doctrine, FighterDecision
from fighter6dof import Fighter6DOF
from frames import euler_from_quat, quat_normalize
from geometry import choose_turn
from integrator import rk4_step
from main import DecisionTrace, build_fighter
from trim import trim_f16


class ControlTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16(alt_ft=30000, mach=.9)

    def fighter(self):
        return build_fighter("B1", "Blue", "F-16 MAV", self.trim, 0, 0, 0, "Blue")

    def test_control_tracks_allocated_target_not_nearest(self):
        fighter = self.fighter()
        fighter.assigned_target_id = "R2"
        tracks = [
            RadarTrack("R1", 1000, np.array([1., 0, 0]),
                       np.array([1000., 0, -9000]), np.zeros(3), 0, 0),
            RadarTrack("R2", 2000, np.array([0., 1, 0]),
                       np.array([0., 2000, -9000]), np.zeros(3), 0, math.pi / 2),
        ]
        self.assertAlmostEqual(target_heading(fighter, tracks), math.pi / 2)
        fighter.awacs_estimates["R2"] = (np.array([0., -2000, -9000]), np.zeros(3))
        self.assertAlmostEqual(target_heading(fighter, tracks[:1]), -math.pi / 2)
        fighter.awacs_estimates.clear()
        fighter.heading_command_rad = .3
        self.assertAlmostEqual(target_heading(fighter, tracks[:1]), .3)

    def test_guidance_target_can_supply_maneuver_bearing(self):
        fighter = self.fighter()
        fighter.assigned_target_id = None
        fighter.guidance_target_id = "R2"
        fighter.awacs_estimates["R2"] = (np.array([0., 2000, -9000]), np.zeros(3))
        self.assertAlmostEqual(target_heading(fighter, []), math.pi / 2)

    def test_guidance_bearing_overrides_combat_target_but_not_fighter_out(self):
        fighter = self.fighter()
        fighter.assigned_target_id = "R4"
        fighter.guidance_target_id = "R1"
        fighter.maneuver_target_id = "R4"
        fighter.observation = SimpleNamespace(sef=(
            SimpleNamespace(identifier="R4", position_ned_m=np.array([30000., 0., -9000.])),
        ))
        track = RadarTrack("R1", 30000., np.array([0., 1., 0.]),
                           np.array([0., 30000., -9000.]), np.zeros(3), 0., 0.)
        self.assertAlmostEqual(target_heading(fighter, [track]), math.pi / 2)
        self.assertAlmostEqual(target_heading(fighter, [track], prefer_maneuver=True), 0.)

    def test_offset_changes_actual_roll_heading_and_flight_path(self):
        fighter = self.fighter()
        defaults = {
            "minimum_altitude_m": 1000, "maximum_altitude_m": 15000,
            "minimum_speed_mps": 150, "maximum_speed_mps": 450,
        }
        track = RadarTrack("R1", 30000, np.array([1., 0, 0]),
                           np.array([30000., 0, self.trim["state"][8]]), np.zeros(3), 0, 0)
        apply_actions(fighter, ("OFFSET_RIGHT_30",), [track], self.trim, defaults)
        model = Fighter6DOF()
        for step in range(200):
            fighter.state = rk4_step(model.derivatives, step * .05, fighter.state, .05,
                                     fighter_controls(fighter, self.trim))
            fighter.state[9:13] = quat_normalize(fighter.state[9:13])
        roll, _, heading = euler_from_quat(fighter.state[9:13])
        self.assertGreater(roll, math.radians(10))
        self.assertGreater(heading, math.radians(10))
        self.assertGreater(fighter.state[7], 100)
        self.assertTrue(np.isfinite(fighter.state).all())
        self.assertAlmostEqual(np.linalg.norm(fighter.state[9:13]), 1)

    def track(self, east=10000):
        return RadarTrack("R1", math.hypot(30000, east), np.array([1., 0, 0]),
                          np.array([30000., east, self.trim["state"][8]]),
                          np.array([-250., 0, 0]), 0, 0)

    def test_direction_and_heading_are_committed_despite_changing_threats(self):
        defaults = Doctrine().defaults
        families = [
            ("OFFSET_RIGHT_30", "OFFSET_LEFT_30"),
            ("OFFSET_RIGHT_45", "OFFSET_LEFT_45"),
            ("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT"),
            ("EMERGENCY_RIGHT_OFFSET_DESCEND", "EMERGENCY_LEFT_OFFSET_DESCEND"),
        ]
        for options in families:
            with self.subTest(options=options):
                fighter = self.fighter()
                fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([0., -1., 0.])}]
                selected, scores = choose_turn(options, fighter, self.track(), defaults)
                self.assertEqual(selected, min(scores, key=lambda item: item[1])[0])
                apply_actions(fighter, [selected], [self.track()], self.trim, defaults)
                heading = fighter.heading_command_rad
                for east in (-25000, 25000, -5000):
                    fighter.mws.alerts[0]["direction_ned"] *= -1
                    choice, scores = choose_turn(options, fighter, self.track(east), defaults)
                    self.assertEqual(choice, selected)
                    self.assertEqual(scores, ())
                    apply_actions(fighter, ["TACTICAL_LAUNCH", choice],
                                  [self.track(east)], self.trim, defaults)
                    self.assertEqual(fighter.heading_command_rad, heading)
                    self.assertTrue(turn_in_progress(fighter))

    def test_capture_requires_heading_and_bank_and_allows_reselection(self):
        fighter = self.fighter()
        defaults = Doctrine().defaults
        options = ("OFFSET_RIGHT_30", "OFFSET_LEFT_30")
        selected, _ = choose_turn(options, fighter, self.track(), defaults)
        apply_actions(fighter, [selected], [self.track()], self.trim, defaults)
        heading = fighter.turn_heading_rad
        fighter.state[9:13] = Rotation.from_euler("ZYX", [heading, 0, math.radians(20)]).as_quat(scalar_first=True)
        self.assertTrue(turn_in_progress(fighter))
        self.assertEqual(choose_turn(options, fighter, self.track(-10000), defaults), (selected, ()))
        fighter.state[9:13] = Rotation.from_euler("Z", heading).as_quat(scalar_first=True)
        self.assertFalse(turn_in_progress(fighter))
        selected, scores = choose_turn(options, fighter, self.track(-10000), defaults)
        self.assertEqual(len(scores), 2)
        apply_actions(fighter, [selected], [self.track(-10000)], self.trim, defaults)
        self.assertNotEqual(fighter.turn_heading_rad, heading)

    def test_out_heading_is_committed_and_safety_can_interrupt(self):
        defaults = Doctrine().defaults
        for action in ("TURN_AGAINST_FIGHTER", "TURN_AGAINST_MISSILE"):
            with self.subTest(action=action):
                fighter = self.fighter()
                fighter.mws.alerts = [{"range_m": 1000,
                                       "direction_ned": np.array([-1., .01, 0.])}]
                apply_actions(fighter, [action], [self.track(-300)], self.trim, defaults)
                heading = fighter.turn_heading_rad
                self.assertIsNotNone(heading)
                fighter.mws.alerts[0]["direction_ned"][1] *= -1
                apply_actions(fighter, [action], [self.track(300)], self.trim, defaults)
                self.assertEqual(fighter.heading_command_rad, heading)
                apply_actions(fighter, ["CLIMB"], [], self.trim, defaults)
                self.assertIsNone(fighter.turn_action)

    def test_abort_to_break_preserves_actual_turn_in_both_directions(self):
        defaults = Doctrine().defaults
        options = ("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT")
        for action in ("TURN_AGAINST_FIGHTER", "TURN_AGAINST_MISSILE"):
            for side in (-1, 1):
                for yaw_deg, bank_deg in ((34, 45), (179, 45), (-179, 45), (34, 0)):
                    with self.subTest(action=action, side=side, yaw=yaw_deg, bank=bank_deg):
                        fighter = self.fighter()
                        yaw = math.radians(yaw_deg)
                        fighter.state[9:13] = Rotation.from_euler(
                            "ZYX", [yaw, 0, side * math.radians(bank_deg)]
                        ).as_quat(scalar_first=True)
                        fighter.turn_action = action
                        fighter.turn_heading_rad = wrap_pi(yaw + side * math.radians(140))
                        # The missile is ahead; break labels are threat-relative.
                        fighter.mws.alerts = [{"range_m": 15000, "direction_ned":
                                               -np.array([math.cos(yaw), math.sin(yaw), 0.])}]
                        selected, scores = choose_turn(options, fighter, self.track(), defaults)
                        self.assertEqual(len(scores), 2)
                        self.assertEqual(selected, options[0 if side > 0 else 1])
                        apply_actions(fighter, [selected], [self.track()], self.trim, defaults)
                        self.assertGreater(side * wrap_pi(fighter.heading_command_rad - yaw), 0)
                        self.assertEqual(fighter.turn_action, selected)

    def test_abort_continuity_uses_geometry_not_break_label(self):
        fighter = self.fighter()
        defaults = Doctrine().defaults
        fighter.state[9:13] = Rotation.from_euler(
            "ZYX", [math.radians(170), 0, math.radians(45)]
        ).as_quat(scalar_first=True)
        fighter.turn_action = "TURN_AGAINST_FIGHTER"
        fighter.turn_heading_rad = math.radians(-100)
        fighter.mws.alerts = [{"range_m": 15000, "direction_ned": np.array([-1., 0., 0.])}]
        selected, _ = choose_turn(("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT"),
                                  fighter, self.track(), defaults)
        self.assertEqual(selected, "MISSILE_BREAK_LEFT")
        apply_actions(fighter, [selected], [self.track()], self.trim, defaults)
        self.assertGreater(wrap_pi(fighter.heading_command_rad - math.radians(170)), 0)

    def test_finished_abort_does_not_constrain_break_scoring(self):
        fighter = self.fighter()
        fighter.turn_action = "TURN_AGAINST_FIGHTER"
        fighter.turn_heading_rad = euler_from_quat(fighter.state[9:13])[2]
        fighter.mws.alerts = [{"range_m": 15000, "direction_ned": np.array([-1., 0., 0.])}]
        self.assertFalse(turn_in_progress(fighter))
        selected, scores = choose_turn(("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT"),
                                       fighter, self.track(), Doctrine().defaults)
        self.assertEqual(selected, min(scores, key=lambda item: item[1])[0])

    def test_mav_abort_is_interrupted_by_same_direction_mws_break(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 1000
        engine = FighterDecision()
        engine.state = "DEFENSIVE_ATTACK"
        position = np.array([44000., -526., self.trim["state"][8]])
        track = RadarTrack("R1", float(np.linalg.norm(position - fighter.state[6:9])),
                           (position - fighter.state[6:9]) / np.linalg.norm(position - fighter.state[6:9]),
                           position, np.array([-250., 0., 0.]), 0., 0.)
        result = engine.update(fighter, [track], [], 101.)
        self.assertEqual(result.rule_id, "R042")
        apply_actions(fighter, result.actions, [track], self.trim, engine.doctrine.defaults)
        fighter.state[9:13] = Rotation.from_euler(
            "ZYX", [34., 0., 45.], degrees=True
        ).as_quat(scalar_first=True)
        fighter.mws.alerts = [{"range_m": 15000, "direction_ned":
                               np.array([-math.cos(.023), math.sin(.023), 0.])}]
        result = engine.update(fighter, [track], [], 105.5)
        self.assertEqual(result.rule_id, "R005")
        self.assertEqual(result.state, "EVADE")
        self.assertEqual(result.actions, ("MISSILE_BREAK_RIGHT",))
        apply_actions(fighter, result.actions, [track], self.trim, engine.doctrine.defaults)
        self.assertGreater(wrap_pi(fighter.heading_command_rad - math.radians(34)), 0)

    def test_wraparound_capture_and_interruption_release_commitment(self):
        fighter = self.fighter()
        fighter.turn_action = "OFFSET_RIGHT_30"
        fighter.turn_heading_rad = math.radians(179)
        fighter.state[9:13] = Rotation.from_euler("Z", -179, degrees=True).as_quat(scalar_first=True)
        self.assertFalse(turn_in_progress(fighter))
        defaults = Doctrine().defaults
        apply_actions(fighter, ["OFFSET_LEFT_45"], [self.track()], self.trim, defaults)
        self.assertTrue(turn_in_progress(fighter))
        apply_actions(fighter, ["MISSILE_BREAK_RIGHT"], [self.track()], self.trim, defaults)
        self.assertEqual(fighter.turn_action, "MISSILE_BREAK_RIGHT")
        self.assertNotEqual(fighter.turn_heading_rad, math.radians(179))
        apply_actions(fighter, ["CLIMB"], [self.track()], self.trim, defaults)
        self.assertIsNone(fighter.turn_action)
        self.assertIsNone(fighter.turn_heading_rad)
        _, scores = choose_turn(("OFFSET_RIGHT_30", "OFFSET_LEFT_30"),
                                fighter, self.track(), defaults)
        self.assertEqual(len(scores), 2)

    def test_missile_only_turn_scores_and_mirrors_without_enemy_track(self):
        defaults = Doctrine().defaults
        options = ("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT")
        selected = []
        for side in (-1, 1):
            fighter = self.fighter()
            fighter.mws.alerts = [{"range_m": 1000,
                                   "direction_ned": np.array([-1., float(side), 0.]) / math.sqrt(2)}]
            choice, scores = choose_turn(options, fighter, None, defaults)
            self.assertEqual(len(scores), 2)
            self.assertEqual(choice, min(scores, key=lambda item: item[1])[0])
            selected.append(choice)
        self.assertNotEqual(*selected)

    def test_decision_retains_direction_across_rules_and_radar_loss(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 1000
        fighter.guidance_missile_ids = ("M1",)
        engine = FighterDecision()
        engine.state = "DEFENSIVE_ATTACK"
        track = self.track()
        # R039 and R038 share the same 30-degree left/right maneuver family.
        for time_s, distance, expected in ((0, 47500, "R039"), (.5, 52500, "R038")):
            fighter.guidance_missile_ids = ("M1",) if time_s == 0 else ()
            track = RadarTrack("R1", distance, track.line_of_sight_ned,
                               np.array([distance, -10000. if time_s else 10000., track.target_position_ned_m[2]]),
                               track.target_velocity_ned_mps, 0, 0)
            result = engine.update(fighter, [track], [], time_s)
            self.assertEqual(result.rule_id, expected)
            if time_s == 0:
                original = result.actions
            else:
                self.assertEqual(result.actions, original)
            apply_actions(fighter, result.actions, [track], self.trim, engine.doctrine.defaults)
        fighter.awacs_estimates["R1"] = (track.target_position_ned_m, track.target_velocity_ned_mps)
        result = engine.update(fighter, [], [], 1)
        self.assertEqual(result.actions, original)
        fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([-1., 0, 0])}]
        result = engine.update(fighter, [], [], 1.5)
        self.assertEqual(result.state, "EVADE")
        self.assertTrue(result.actions[0].startswith("MISSILE_BREAK_"))
        apply_actions(fighter, result.actions, [], self.trim, engine.doctrine.defaults)
        self.assertEqual(fighter.turn_action, result.actions[0])

    def test_repeated_threat_updates_allow_actual_turn_completion(self):
        fighter = self.fighter()
        defaults = Doctrine().defaults
        options = ("OFFSET_RIGHT_30", "OFFSET_LEFT_30")
        selected, _ = choose_turn(options, fighter, self.track(0), defaults)
        apply_actions(fighter, [selected], [self.track(0)], self.trim, defaults)
        heading = fighter.heading_command_rad
        model = Fighter6DOF()
        for step in range(12000):
            if step % 100 == 0:
                track = self.track(10000 if step % 200 else -10000)
                choice, _ = choose_turn(options, fighter, track, defaults)
                self.assertEqual(choice, selected)
                apply_actions(fighter, [choice], [track], self.trim, defaults)
                self.assertEqual(fighter.heading_command_rad, heading)
            fighter.state = rk4_step(model.derivatives, step * .005, fighter.state, .005,
                                     fighter_controls(fighter, self.trim))
            fighter.state[9:13] = quat_normalize(fighter.state[9:13])
            if not turn_in_progress(fighter):
                break
        self.assertFalse(turn_in_progress(fighter))
        roll, _, yaw = euler_from_quat(fighter.state[9:13])
        self.assertLessEqual(abs(wrap_pi(heading - yaw)), math.radians(3))
        self.assertLessEqual(abs(roll), math.radians(5))
        self.assertGreater(abs(yaw), math.radians(25))

    def test_trace_exposes_rule_candidates_actions_and_unmatched_hold(self):
        fighter = self.fighter()
        fighter.assigned_target_id = "R1"
        fighter.guidance_missile_ids = ("M1",)
        decision = SimpleNamespace(
            previous_state="ATTACK", state="DEFENSIVE_ATTACK",
            previous_actions=("TRACK",), actions=("OFFSET_RIGHT_30",),
            rule_id="R038", matched_rule_ids=("R038", "R016"),
            assigned_target_id="R1", guidance_missile_ids=("M1",),
            assessment_target_id="R1", launched_missile_id=None,
            fired=False, events=frozenset({"RWR_LOCK_WARNING"}),
            conditions=frozenset({"PHASE_1_2"}),
            assessment=LaunchAssessment(1, 1, 1, 80000, True),
            engagement_angles_deg=(10., 20., 30.),
            turn_scores=(("OFFSET_RIGHT_30", 1.), ("OFFSET_LEFT_30", .5)),
            assessment_range_m=45000., intercept_predicted=False,
        )
        stream = io.StringIO()
        trace = DecisionTrace(stream)
        self.assertIn("rule=R038", trace.record(0, fighter, decision))
        self.assertIsNone(trace.record(65.5, fighter, decision))
        fighter.assigned_target_id = "R2"
        fighter.guidance_missile_ids = ()
        decision.rule_id = None
        decision.matched_rule_ids = ()
        self.assertIn("rule=UNMATCHED", trace.record(125, fighter, decision))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["time_mmss"] for row in rows], ["00:00", "01:05", "02:05"])
        self.assertEqual(rows[0]["matched_rules"], "R038;R016")
        self.assertEqual(rows[0]["previous_actions"], "TRACK")
        self.assertEqual(rows[0]["actions"], "OFFSET_RIGHT_30")
        self.assertEqual(rows[0]["target"], "R1")
        self.assertEqual(rows[0]["guidance_missiles"], "M1")
        self.assertAlmostEqual(float(rows[0]["fuel_remaining_lb"]), fighter.fuel_remaining_lb)
        self.assertEqual(rows[0]["assessment_target"], "R1")
        self.assertEqual(float(rows[0]["assessment_range_m"]), 45000.)
        self.assertEqual(rows[0]["intercept_predicted"], "False")
        self.assertEqual(float(rows[0]["aspect_angle_deg"]), 10.)
        self.assertEqual(float(rows[0]["heading_cross_angle_deg"]), 20.)
        self.assertEqual(float(rows[0]["antenna_train_angle_deg"]), 30.)
        self.assertEqual(rows[0]["turn_scores"], "OFFSET_RIGHT_30:1.000000;OFFSET_LEFT_30:0.500000")
        self.assertEqual(rows[-1]["selected_rule"], "UNMATCHED")
        self.assertEqual(rows[-1]["target"], "R1")
        self.assertEqual(rows[-1]["guidance_missiles"], "M1")


if __name__ == "__main__":
    unittest.main()
