import math
import unittest
from scoring import (
    guidance_fighter_target_distance_score,
    guidance_weight,
    target_allocation_weight,
    target_fuel_score,
    target_radar_score,
    target_stability_score,
    target_status_score,
    target_yaw_angle_score,
)

from scoring import (
    fighter_missile_distance_score,
    fuel_score,
    guidance_component_cost,
    radar_score,
    status_score,
    target_distance_score,
    yaw_angle_score,
)


class FullGuidanceWeightTests(unittest.TestCase):
    def test_distance_boundaries(self):
        for distance, expected in (
                (0, 1.5 - .5 * math.exp(-4)),
                (39, 1.5 - .5 * math.exp(-.1)), (40, 1), (90, 1),
                (95, 1.5 - .5 * math.exp(-.5)),
                (100, 1.5 - .5 * math.exp(-1)), (100.001, 2)):
            self.assertAlmostEqual(guidance_fighter_target_distance_score(distance), expected)
        for invalid in (-1, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                guidance_fighter_target_distance_score(invalid)

    def test_six_factor_product(self):
        expected = ((1.5 - .5 * math.exp(-.5)) *
                    (1.2 - .2 * math.exp(-.5)) *
                    (1.5 + .5 * math.exp(-.5)) * 1.5 * 1.2 *
                    (1.5 - .5 * math.exp(-1)))
        self.assertAlmostEqual(guidance_weight(
            95, 50, 2250, "ATTACK", False, 150, guiding=True, consistent=False), expected)


class TargetDistanceScoreTests(unittest.TestCase):
    def test_supplied_piecewise_values(self):
        for distance, expected in (
            (0, .1), (10, .1), (19.999, .1), (20, .1),
            (30, 1 - .9 * math.exp(-2)), (40, 1), (50, 1), (60, 1),
            (80, 1 + .7 * math.log(1 + 20 / 60)),
            (120, 1 + .7 * math.log(2)),
        ):
            with self.subTest(distance_km=distance):
                self.assertAlmostEqual(target_distance_score(distance), expected)

    def test_exact_boundary_ownership(self):
        below_40 = math.nextafter(40., 0.)
        self.assertAlmostEqual(target_distance_score(below_40),
                               1 - .9 * math.exp(-.2 * (below_40 - 20)))
        self.assertLess(target_distance_score(below_40), target_distance_score(40))
        self.assertEqual(target_distance_score(60), 1)
        self.assertGreater(target_distance_score(60.001), 1)

    def test_invalid_distance(self):
        for distance in (-1, -math.inf, math.inf, math.nan):
            with self.subTest(distance_km=distance):
                with self.assertRaises(ValueError):
                    target_distance_score(distance)


class TargetAllocationScoreTests(unittest.TestCase):
    def test_yaw_piecewise_values_and_validation(self):
        for angle, expected in (
            (0, 1), (30, 1),
            (90, 1 + .5 * math.log1p(60 / 150)),
            (180, 1 + .5 * math.log(2)),
        ):
            with self.subTest(angle=angle):
                self.assertAlmostEqual(target_yaw_angle_score(angle), expected)
        for angle in (-1, 180.001, math.nan, math.inf, None):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                target_yaw_angle_score(angle)

    def test_fuel_piecewise_values_and_validation(self):
        for fuel, expected in (
            (0, 2), (1499.999, 2), (1500, 2),
            (2250, 1.5 + .5 * math.exp(-.5)),
            (3000, 1.5 + .5 * math.exp(-1)), (3000.001, 1),
        ):
            with self.subTest(fuel_lb=fuel):
                self.assertAlmostEqual(target_fuel_score(fuel), expected)
        self.assertGreater(target_fuel_score(3000), target_fuel_score(3000.001))
        for fuel in (-1, math.nan, math.inf, None):
            with self.subTest(fuel_lb=fuel), self.assertRaises(ValueError):
                target_fuel_score(fuel)

    def test_status_radar_and_stability_factors(self):
        self.assertEqual(target_status_score("s2"), 1)
        self.assertEqual(target_status_score("ATTACK"), 1)
        self.assertEqual(target_status_score("s3"), 1.2)
        self.assertEqual(target_status_score("DEFENSIVE_ATTACK"), 1.2)
        self.assertEqual(target_status_score("s1"), 1)
        self.assertEqual(target_radar_score(True), 1)
        self.assertEqual(target_radar_score(False), 1.2)
        with self.assertRaises(ValueError):
            target_radar_score(1)
        self.assertEqual(target_stability_score("R1", None), 1)
        self.assertEqual(target_stability_score("R1", "R1"), 1)
        self.assertEqual(target_stability_score("R2", "R1"), 1.5)

    def test_full_target_weight_multiplies_all_factors(self):
        expected = (
            target_distance_score(30)
            * target_yaw_angle_score(60)
            * target_fuel_score(2250)
            * target_status_score("s3")
            * target_radar_score(False)
            * target_stability_score("R2", "R1")
        )
        self.assertAlmostEqual(
            target_allocation_weight(30, 60, 2250, "s3", False, "R2", "R1"),
            expected,
        )


class YawAngleScoreTests(unittest.TestCase):
    def test_piecewise_values_and_boundaries(self):
        for angle, expected in (
            (0, 1), (30, 1), (45, 1),
            (math.nextafter(45., math.inf), 1),
            (50, 1.2 - .2 * math.exp(-.5)),
            (60, 1.2 - .2 * math.exp(-1.5)),
            (math.nextafter(60., math.inf), 1.2),
            (90, 1.6), (120, 2),
            (math.nextafter(120., math.inf), 2), (180, 2),
        ):
            with self.subTest(angle=angle):
                self.assertAlmostEqual(yaw_angle_score(angle), expected)

    def test_jump_above_60_is_preserved(self):
        self.assertGreater(yaw_angle_score(math.nextafter(60., math.inf)),
                           yaw_angle_score(60))

    def test_invalid_angles(self):
        for angle in (-1, 180.001, math.nextafter(180., math.inf),
                      math.nan, math.inf, -math.inf, None, "45"):
            with self.subTest(angle=angle):
                with self.assertRaises(ValueError):
                    yaw_angle_score(angle)


class FuelScoreTests(unittest.TestCase):
    def test_piecewise_values_and_boundaries(self):
        for fuel, expected in (
            (0, 2), (1000, 2), (math.nextafter(1500., 0.), 2),
            (1500, 2), (2250, 1.5 + .5 * math.exp(-.5)),
            (math.nextafter(3000., 0.), 1.5 + .5 * math.exp(-1)),
            (3000, 1), (math.nextafter(3000., math.inf), 1),
            (10000, 1),
        ):
            with self.subTest(fuel_lb=fuel):
                self.assertAlmostEqual(fuel_score(fuel), expected)

    def test_jump_at_3000_is_preserved(self):
        self.assertGreater(fuel_score(math.nextafter(3000., 0.)),
                           fuel_score(3000))

    def test_invalid_fuel(self):
        for fuel in (-1, math.nan, math.inf, -math.inf, None, "1500"):
            with self.subTest(fuel_lb=fuel):
                with self.assertRaises(ValueError):
                    fuel_score(fuel)


class StatusScoreTests(unittest.TestCase):
    def test_non_guiding_states_and_aliases(self):
        for state, expected in (
            ("ATTACK", 1), ("s2", 1), ("attack", 1),
            ("DEFENSIVE_ATTACK", 1.2), ("s3", 1.2),
            ("defensive_attack", 1.2), ("AUXILIARY", .2), ("s4", .2),
        ):
            for consistent in (True, False):
                with self.subTest(state=state, consistent=consistent):
                    self.assertEqual(status_score(state, consistent=consistent),
                                     expected)

    def test_guidance_states_are_inherently_guiding(self):
        for state in ("GUIDANCE", "guidance", "s8", "S8"):
            for guiding in (False, True):
                for consistent, expected in ((True, .9), (False, 1.5)):
                    with self.subTest(state=state, guiding=guiding,
                                      consistent=consistent):
                        self.assertEqual(status_score(
                            state, guiding=guiding, consistent=consistent),
                            expected)

    def test_guiding_overrides_even_unknown_state(self):
        for state in ("ATTACK", "DEFENSIVE_ATTACK", "AUXILIARY", "CRUISE",
                      "unknown", None, 2, []):
            for consistent, expected in ((True, .9), (False, 1.5)):
                with self.subTest(state=state, consistent=consistent):
                    self.assertEqual(status_score(
                        state, guiding=True, consistent=consistent), expected)

    def test_other_states_are_invalid_without_guidance(self):
        for state in ("CRUISE", "DEFENSIVE", "s1", "s5", "", None, 2, []):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    status_score(state)

    def test_guidance_flags_must_be_boolean(self):
        for value in ("False", 0, 1, None):
            for flag in ("guiding", "consistent"):
                with self.subTest(flag=flag, value=value):
                    with self.assertRaises(ValueError):
                        status_score("ATTACK", **{flag: value})


class RadarScoreTests(unittest.TestCase):
    def test_boolean_values(self):
        self.assertEqual(radar_score(True), 1)
        self.assertEqual(radar_score(False), 1.2)

    def test_non_boolean_values_are_rejected(self):
        for detected in ("False", "True", "", 0, 1, None, [], math.nan):
            with self.subTest(detected=detected):
                with self.assertRaises(ValueError):
                    radar_score(detected)


class FighterMissileDistanceScoreTests(unittest.TestCase):
    def test_piecewise_values_and_boundaries(self):
        for distance, expected in (
            (0, 1), (25, 1), (math.nextafter(50., 0.), 1),
            (50, 1), (math.nextafter(50., math.inf), 1),
            (150, 1.5 - .5 * math.exp(-1)),
            (math.nextafter(300., 0.), 1.5 - .5 * math.exp(-2.5)),
            (300, 1.5 - .5 * math.exp(-2.5)),
            (math.nextafter(300., math.inf), 2), (1000, 2),
        ):
            with self.subTest(distance_km=distance):
                self.assertAlmostEqual(
                    fighter_missile_distance_score(distance), expected)

    def test_jump_above_300_is_preserved(self):
        self.assertLess(fighter_missile_distance_score(300),
                        fighter_missile_distance_score(
                            math.nextafter(300., math.inf)))

    def test_invalid_distances(self):
        for distance in (-1, math.nan, math.inf, -math.inf, None, "50"):
            with self.subTest(distance_km=distance):
                with self.assertRaises(ValueError):
                    fighter_missile_distance_score(distance)


class GuidanceComponentCostTests(unittest.TestCase):
    def test_product_of_exactly_five_known_factors(self):
        expected = ((1.2 - .2 * math.exp(-.5))
                    * (1.5 + .5 * math.exp(-.5)) * .2 * 1.2
                    * (1.5 - .5 * math.exp(-1)))
        self.assertAlmostEqual(guidance_component_cost(
            50, 2250, "AUXILIARY", False, 150), expected)

    def test_guidance_consistency_and_precedence(self):
        for state, guiding in (("GUIDANCE", False), ("s8", False),
                               ("ATTACK", True), ("unknown", True)):
            for consistent, expected in ((True, .9), (False, 1.5)):
                with self.subTest(state=state, guiding=guiding,
                                  consistent=consistent):
                    self.assertAlmostEqual(guidance_component_cost(
                        0, 3000, state, True, 0, guiding=guiding,
                        consistent=consistent), expected)

    def test_invalid_component_inputs_propagate(self):
        valid = [0, 3000, "ATTACK", True, 0]
        for index, invalid_values in (
            (0, (-1, 181, math.nan, math.inf, -math.inf)),
            (1, (-1, math.nan, math.inf, -math.inf)),
            (2, ("CRUISE", None)),
            (3, ("False", 0, None)),
            (4, (-1, math.nan, math.inf, -math.inf)),
        ):
            for invalid in invalid_values:
                values = valid.copy()
                values[index] = invalid
                with self.subTest(index=index, value=invalid):
                    with self.assertRaises(ValueError):
                        guidance_component_cost(*values)

    def test_guidance_flags_are_keyword_only_and_validated(self):
        with self.assertRaises(TypeError):
            guidance_component_cost(0, 3000, "ATTACK", True, 0, True)
        for flag in ("guiding", "consistent"):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError):
                    guidance_component_cost(
                        0, 3000, "ATTACK", True, 0, **{flag: "False"})


if __name__ == "__main__":
    unittest.main()
