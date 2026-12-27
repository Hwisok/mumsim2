import unittest

from combat import AmraamLauncher
from decision import Doctrine, event_expression_matches, matches, range_events


class SECADoctrineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doctrine = Doctrine()

    def test_complete_new_doctrine_structure(self):
        self.assertEqual(self.doctrine.data["eta"]["name"], "SECA_DOCTRINE")
        self.assertEqual(len(self.doctrine.rules), 25)
        self.assertEqual(
            {name: value["code"] for name, value in self.doctrine.data["states"].items()},
            {
                "CRUISE": "s0",
                "SEARCH": "s1",
                "FAST_APPROACH": "s2",
                "OFFENSE": "s3",
                "EVADE": "s4",
                "DEFENSE": "s5",
            },
        )
        self.assertEqual(
            {name: value["code"] for name, value in self.doctrine.data["actions"].items()},
            {"TRACK_ENEMY": "a0", "U_TURN": "a1", "F_POLE": "a2", "TURN_90": "a3"},
        )

    def test_new_simulation_units_are_normalized(self):
        simulation = self.doctrine.data["simulation"]
        self.assertAlmostEqual(simulation["battlefield_length_m"], 50 * 1852)
        self.assertAlmostEqual(simulation["battlefield_width_m"], 50 * 1852)
        self.assertAlmostEqual(simulation["ground_collision_altitude_m"], 50 * 0.3048)
        self.assertAlmostEqual(simulation["aircraft_collision_distance_m"], 50 * 0.3048)
        self.assertEqual(simulation["duration_s"], 100)

    def test_state_event_action_codes_are_resolved(self):
        rules = {rule["id"]: rule for rule in self.doctrine.rules}
        self.assertEqual(rules["R003"]["state"], "SEARCH")
        self.assertEqual(rules["R003"]["action"], "TRACK_ENEMY")
        self.assertEqual(rules["R003"]["next_state"], "FAST_APPROACH")
        self.assertEqual(rules["R004"]["action"], "TURN_90")
        self.assertEqual(rules["R005"]["next_state"], "DEFENSE")

    def test_boolean_event_expressions(self):
        self.assertTrue(event_expression_matches(
            "e0 or (e0 and e1) or (e0 and e2)",
            {"FCR_ILLUMINATES_ENEMY"},
        ))
        self.assertTrue(event_expression_matches(
            "e3 or (e4 and e7) or (e4 and e9)",
            {"ATTACKED_BY_MR_MISSILE", "DISTANCE_TO_ENEMY_LT_Dm"},
        ))
        self.assertTrue(event_expression_matches("not e4", set()))
        self.assertFalse(event_expression_matches("not e4", {"ATTACKED_BY_MR_MISSILE"}))
        self.assertTrue(matches("NONE", set(), set()))
        self.assertFalse(matches("NONE", {"FCR_ILLUMINATES_ENEMY"}, set()))

    def test_primary_rule_selection(self):
        self.assertEqual(
            self.doctrine.select_rule("CRUISE", "MAV", set(), set())["id"],
            "R001",
        )
        self.assertEqual(
            self.doctrine.select_rule(
                "SEARCH", "MAV", {"FCR_ILLUMINATES_ENEMY"}, set())["id"],
            "R003",
        )
        self.assertEqual(
            self.doctrine.select_rule(
                "DEFENSE", "MAV",
                {"ATTACKED_BY_SR_MISSILE", "ATTACKED_BY_MR_MISSILE"}, set())["id"],
            "R025",
        )

    def test_dm_event_uses_amraam_maximum_launch_range(self):
        maximum_range = AmraamLauncher.launch_range_m
        self.assertEqual(maximum_range, 80000.0)
        self.assertNotIn(
            "DISTANCE_TO_ENEMY_LT_Dm",
            range_events(maximum_range),
        )
        self.assertIn(
            "DISTANCE_TO_ENEMY_LT_Dm",
            range_events(maximum_range - 1),
        )
        self.assertNotIn(
            "DISTANCE_TO_ENEMY_LT_Dm",
            range_events(maximum_range + 1),
        )


if __name__ == "__main__":
    unittest.main()
