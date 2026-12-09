import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from combat import AmraamLauncher, RadarTrack, evaluate_launch_condition
from decision import Doctrine, FighterDecision
from f16_tables import F16Tables
from main import build_fighter
from trim import trim_f16


class ValueDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16()

    def fighter(self):
        return build_fighter("B1", "Blue", "F-16 MAV", self.trim, 0, 0, 0, "Blue")

    def track(self, fighter, distance=30000):
        return RadarTrack("R1", distance, np.array([1., 0, 0]),
                          np.array([float(distance), 0, fighter.state[8]]),
                          np.array([-250., 0, 0]), 0., 0.)

    def test_k_six_remaining_factor_and_dvalue_equality(self):
        fighter = self.fighter()
        self.assertEqual(AmraamLauncher.missile_count, 6)
        for remaining in range(7):
            result = evaluate_launch_condition(self.track(fighter), remaining, 0, False)
            self.assertAlmostEqual(result.g_left, (remaining + 6 - 2) / (2 * 6 - 2))
        equal = evaluate_launch_condition(self.track(fighter, 40000), 1, 0, False)
        self.assertTrue(equal.is_authorized)
        self.assertAlmostEqual(equal.d_value_m, 40000)
        beyond = evaluate_launch_condition(self.track(fighter, 40001), 1, 0, False)
        self.assertFalse(beyond.is_authorized)

    def test_security_and_weapon_threat_flags_feed_actual_assessment(self):
        for threat in ("none", "rwr", "mws", "low_altitude", "high_altitude", "speed", "fuel"):
            with self.subTest(threat=threat):
                fighter = self.fighter()
                doctrine = Doctrine()
                engine = FighterDecision(doctrine)
                fighter.launcher.next_launch_time = 100
                if threat == "rwr":
                    fighter.rwr.lock_alert = True
                elif threat == "mws":
                    fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([-1., 0, 0])}]
                elif threat == "low_altitude":
                    fighter.state[8] = -499
                elif threat == "high_altitude":
                    fighter.state[8] = -20001
                elif threat == "speed":
                    fighter.state[:3] = [.24 * F16Tables.speed_of_sound(-fighter.state[8]), 0, 0]
                elif threat == "fuel":
                    fighter.fuel_remaining_s = 1
                missiles = [SimpleNamespace(active=True, launcher_side="Blue",
                                            launcher_id="B2", target_id="R1")]
                decision = engine.update(fighter, [self.track(fighter)], missiles, 0)
                expected = .8 if threat == "none" else 1.
                self.assertAlmostEqual(decision.assessment.g_track, expected)
                self.assertAlmostEqual(decision.assessment.d_value_m, expected * 80000)
                self.assertFalse(decision.fired)

    def test_threat_clears_without_latched_previous_state(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 100
        engine = FighterDecision()
        fighter.state[:3] = [60., 0, 0]
        missiles = [SimpleNamespace(active=True, launcher_side="Blue", target_id="R1", launcher_id="B2")]
        first = engine.update(fighter, [self.track(fighter)], missiles, 0)
        self.assertIn("SPEED_TOO_LOW", first.events)
        fighter.state[:3] = self.trim["state"][:3]
        second = engine.update(fighter, [self.track(fighter)], missiles, .5)
        self.assertEqual(second.previous_state, "PROTECT")
        self.assertAlmostEqual(second.assessment.g_track, .8)
        self.assertNotIn("SPEED_TOO_LOW", second.events)

    def test_constant_velocity_intercept_gates_autonomous_launch(self):
        for distance, velocity, expected in (
                (30000, 250., False), (30000, -250., True), (10000, 250., True),
                (64000, 250., False)):
            with self.subTest(distance=distance, velocity=velocity):
                fighter = self.fighter()
                if distance == 64000:
                    fighter.launcher.remaining = 4
                engine = FighterDecision(initial_state="ATTACK")
                track = replace(self.track(fighter, distance),
                                target_velocity_ned_mps=np.array([velocity, 0., 0.]))
                remaining = fighter.launcher.remaining
                missiles = []
                decision = engine.update(fighter, [track], missiles, 0)
                self.assertTrue(decision.assessment.is_authorized)
                if distance == 64000:
                    self.assertEqual(decision.assessment.d_value_m, 64000.)
                self.assertEqual(decision.assessment_range_m, distance)
                self.assertEqual(decision.intercept_predicted, expected)
                self.assertEqual(decision.fired, expected)
                self.assertEqual(fighter.launcher.remaining, remaining - int(expected))
                self.assertEqual(len(missiles), int(expected))

    def test_intercept_prediction_not_run_when_launcher_is_not_ready(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 5
        engine = FighterDecision(initial_state="ATTACK")
        with patch("decision.predict_intercept") as predict:
            result = engine.update(fighter, [self.track(fighter)], [], 0)
        predict.assert_not_called()
        self.assertIsNone(result.intercept_predicted)
        self.assertFalse(result.fired)

    def test_explicit_tactical_launch_keeps_its_existing_exception(self):
        fighter = self.fighter()
        doctrine = Doctrine()
        doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        doctrine.rules = [{
            "id": "TEST", "state": "ANY", "next_state": "ATTACK",
            "decision": {"choose_one": ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"]},
            "action": ["TRACK"],
        }]
        engine = FighterDecision(doctrine, initial_state="ATTACK")
        with patch("decision.predict_intercept", return_value=False):
            decision = engine.update(fighter, [self.track(fighter)], [], 0)
        self.assertFalse(decision.intercept_predicted)
        self.assertIn("TACTICAL_LAUNCH", decision.actions)

    def test_safety_threat_reaches_rule_requested_tactical_assessment(self):
        fighter = self.fighter()
        fighter.state[8] = -499
        doctrine = Doctrine()
        doctrine.defaults["tactical_launch_exception"] = True
        doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        engine = FighterDecision(doctrine)
        engine.state = "ATTACK"
        doctrine.rules = [{"id": "TEST", "state": "ANY", "next_state": "ATTACK",
                          "decision": {"choose_one": ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"]},
                          "action": ["TRACK"]}]
        fighter.launcher.next_launch_time = 100
        with patch("decision.evaluate_launch_condition", wraps=evaluate_launch_condition) as score:
            engine.update(fighter, [self.track(fighter)], [], 0)
        self.assertEqual(score.call_count, 2)
        self.assertTrue(all(call.args[3] for call in score.call_args_list))
        self.assertTrue(score.call_args.kwargs["tactical"])


if __name__ == "__main__":
    unittest.main()
