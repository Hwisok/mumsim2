import math
import unittest
from types import SimpleNamespace

import numpy as np

from allocation import TeamAllocator, fuel_above_bingo
from combat import (
    Amraam,
    AmraamLauncher,
    FireControlRadar,
    KinematicState,
    RadarTrack,
    aircraft_kinematics,
    evaluate_launch_condition,
)
from f16_tables import F16Tables


class AssignmentFallbackTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "enabled": True,
            "method": "HUNGARIAN",
            "reevaluate_hz": 1.0,
            "hysteresis_s": 10.0,
            "constraints": {"max_shooters_per_target": 1, "max_targets_per_shooter": 1},
        }
        self.allocator = TeamAllocator(SimpleNamespace(data={
            "target_assignment": self.config,
            "global": {
                "fuel_bingo_frac": 0.2, "assignment_hz": 1.0,
                "assignment_hysteresis_s": 10.0,
            },
        }))

    def fighter(self, identifier="B1", north=0.0, remaining=6, fuel=100.0, side="Blue"):
        state = np.zeros(13)
        state[0] = 250.0
        state[6:9] = [north, 0.0, -9000.0]
        state[9] = 1.0
        launcher = AmraamLauncher(identifier)
        launcher.remaining = remaining
        return SimpleNamespace(
            identifier=identifier, side=side, alive=True, state=state,
            launcher=launcher, fuel_remaining_s=fuel, fuel_capacity_s=100.0,
            awacs_estimates={}, assigned_target_id=None,
        )

    def observe(self, fighter, **targets):
        fighter.awacs_estimates = {
            target: (np.array([north, 0.0, -9000.0]), np.zeros(3))
            for target, north in targets.items()
        }

    def track(self, target, north):
        return RadarTrack(
            target, abs(north), np.array([1.0, 0.0, 0.0]),
            np.array([north, 0.0, -9000.0]), np.zeros(3), 0.0, 0.0,
        )

    def test_no_primary_slots_assigns_all_living_observers(self):
        self.config["constraints"]["max_shooters_per_target"] = 0
        first, second = self.fighter(), self.fighter("B2", 100_000.0)
        for fighter in (first, second):
            self.observe(fighter, R1=10_000.0, R2=90_000.0)
        self.allocator.targets([first, second], {}, 0.0)
        self.assertEqual(first.assigned_target_id, "R1")
        self.assertEqual(second.assigned_target_id, "R2")
        self.assertTrue(first.assignment_is_fallback)
        self.assertTrue(second.assignment_is_fallback)

    def test_no_observed_targets_leaves_all_fighters_unassigned(self):
        fighters = [self.fighter(), self.fighter("B2", remaining=0)]
        self.allocator.targets(fighters, {}, 0.0)
        for fighter in fighters:
            self.assertIsNone(fighter.assigned_target_id)
            self.assertFalse(fighter.assignment_is_fallback)

    def test_large_distance_factor_still_allows_primary_assignment(self):
        fighters = [self.fighter(), self.fighter("B2")]
        for fighter in fighters:
            self.observe(fighter, R1=1e12)
        self.allocator.targets(fighters, {}, 0.0)
        for fighter in fighters:
            self.assertEqual(fighter.assigned_target_id, "R1")
        self.assertEqual(sum(not f.assignment_is_fallback for f in fighters), 1)

    def test_all_shooters_ineligible_still_get_fallbacks(self):
        fighters = [self.fighter(remaining=0), self.fighter("B2", fuel=20.0)]
        for fighter in fighters:
            self.observe(fighter, R1=10_000.0)
        self.allocator.targets(fighters, {}, 0.0)
        for fighter in fighters:
            self.assertEqual(fighter.assigned_target_id, "R1")
            self.assertTrue(fighter.assignment_is_fallback)

    def test_pound_bingo_config_overrides_legacy_fraction_and_invalidates_primary(self):
        fighter = self.fighter()
        fighter.fuel_remaining_lb = 1500.0
        self.allocator.doctrine.data["simulation"] = {"fuel_bingo_lb": 1000.0}
        self.observe(fighter, R1=10_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.assertFalse(fighter.assignment_is_fallback)
        self.allocator.doctrine.data["simulation"]["fuel_bingo_lb"] = 1500.0
        self.allocator.targets([fighter], {}, 0.1)
        self.assertEqual(fighter.assigned_target_id, "R1")
        self.assertTrue(fighter.assignment_is_fallback)
        self.allocator.doctrine.data["simulation"]["fuel_bingo_lb"] = 1499.0
        self.allocator.targets([fighter], {}, 1.2)
        self.assertFalse(fighter.assignment_is_fallback)

    def test_pound_bingo_roundoff_does_not_enable_primary_engagement(self):
        fighter = self.fighter()
        fighter.fuel_remaining_lb = 1000.0000000000001
        self.allocator.doctrine.data["simulation"] = {"fuel_bingo_lb": 1000.0}
        self.observe(fighter, R1=10_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.assertEqual(fighter.assigned_target_id, "R1")
        self.assertTrue(fighter.assignment_is_fallback)

    def test_fuel_above_bingo_helper_boundary_tolerance(self):
        fighter = self.fighter()
        for remaining, expected in (
            (999.0, False), (1000.0, False),
            (1000.0000000000001, False), (1000.0 + 0.5e-9, False),
            (1000.0 + 2e-9, True), (1001.0, True),
        ):
            with self.subTest(remaining=remaining):
                fighter.fuel_remaining_lb = remaining
                self.assertEqual(fuel_above_bingo(fighter, 1000.0), expected)

    def test_pound_fuel_can_be_primary_despite_low_legacy_fraction(self):
        fighter = self.fighter(fuel=1.0)
        fighter.fuel_remaining_lb = 1001.0
        self.allocator.doctrine.data["simulation"] = {"fuel_bingo_lb": 1000.0}
        self.observe(fighter, R1=10_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.assertEqual(fighter.assigned_target_id, "R1")
        self.assertFalse(fighter.assignment_is_fallback)

    def test_fewer_targets_than_fighters_shares_without_consuming_primary_slots(self):
        fighters = [self.fighter(f"B{i}", i * 1000.0) for i in range(4)]
        for fighter in fighters:
            self.observe(fighter, R1=10_000.0)
        self.allocator.targets(fighters, {}, 0.0)
        self.assertTrue(all(f.assigned_target_id == "R1" for f in fighters))
        self.assertEqual(sum(not f.assignment_is_fallback for f in fighters), 1)

    def test_armed_unarmed_and_bingo_obtain_assignments_but_only_armed_is_primary(self):
        armed = self.fighter()
        unarmed = self.fighter("B2", remaining=0)
        bingo = self.fighter("B3", fuel=20.0)
        for fighter in (armed, unarmed, bingo):
            self.observe(fighter, R1=10_000.0)
        self.allocator.targets([armed, unarmed, bingo], {}, 0.0)
        self.assertTrue(all(f.assigned_target_id == "R1" for f in (armed, unarmed, bingo)))
        self.assertFalse(armed.assignment_is_fallback)
        self.assertTrue(unarmed.assignment_is_fallback)
        self.assertTrue(bingo.assignment_is_fallback)
        assessment = evaluate_launch_condition(self.track("R1", 10_000.0), 0, 0, False)
        self.assertIsNone(unarmed.launcher.try_launch(
            0.0, aircraft_kinematics(unarmed.identifier, unarmed.state),
            self.track("R1", 10_000.0), assessment,
        ))
        self.assertEqual((bingo.launcher.remaining, unarmed.launcher.remaining), (6, 0))

    def test_observations_are_per_observer_and_fcr_overrides_awacs(self):
        self.config["constraints"]["max_shooters_per_target"] = 0
        first, second, blind = self.fighter(), self.fighter("B2"), self.fighter("B3")
        self.observe(first, R1=10_000.0, R2=30_000.0)
        self.observe(second, R3=40_000.0)
        self.allocator.targets(
            [first, second, blind], {"B1": [self.track("R1", 60_000.0)]}, 0.0,
        )
        self.assertEqual(first.assigned_target_id, "R2")
        self.assertEqual(second.assigned_target_id, "R3")
        self.assertIsNone(blind.assigned_target_id)
        self.assertFalse(blind.assignment_is_fallback)

    def test_fallback_nearest_updates_without_waiting_for_primary_rate_or_hysteresis(self):
        fighter = self.fighter(remaining=0)
        self.observe(fighter, R1=10_000.0, R2=30_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.observe(fighter, R1=40_000.0, R2=5000.0)
        self.allocator.targets([fighter], {}, 0.1)
        self.assertEqual(fighter.assigned_target_id, "R2")
        self.observe(fighter)
        self.allocator.targets([fighter], {}, 0.2)
        self.assertIsNone(fighter.assigned_target_id)
        self.assertFalse(fighter.assignment_is_fallback)

    def test_target_death_and_own_death_clear_stale_assignments(self):
        fighter, enemy = self.fighter(), self.fighter("R1", side="Red")
        self.observe(fighter, R1=10_000.0, R2=30_000.0)
        self.allocator.targets([fighter, enemy], {}, 0.0)
        enemy.alive = False
        self.allocator.targets([fighter, enemy], {}, 0.1)
        self.assertEqual(fighter.assigned_target_id, "R2")
        fighter.alive = False
        self.allocator.targets([fighter, enemy], {}, 0.2)
        self.assertIsNone(fighter.assigned_target_id)
        self.assertFalse(fighter.assignment_is_fallback)

    def test_lost_primary_observation_reassigns_before_next_update(self):
        fighter = self.fighter()
        self.observe(fighter, R1=10_000.0, R2=30_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.observe(fighter, R2=30_000.0)
        self.allocator.targets([fighter], {}, 0.1)
        self.assertEqual(fighter.assigned_target_id, "R2")
        self.assertFalse(fighter.assignment_is_fallback)

    def test_fallback_never_reserves_a_primary_slot_during_hysteresis(self):
        first, second = self.fighter(), self.fighter("B2", north=50_000.0)
        for fighter in (first, second):
            self.observe(fighter, R1=10_000.0)
        self.allocator.targets([first, second], {}, 0.0)
        self.assertFalse(first.assignment_is_fallback)
        self.assertTrue(second.assignment_is_fallback)
        first.launcher.remaining = 0
        self.allocator.targets([first, second], {}, 0.1)
        self.assertTrue(first.assignment_is_fallback)
        self.assertFalse(second.assignment_is_fallback)
        self.assertEqual(self.allocator.changed_at["B2"], 0.1)
        self.observe(second, R1=80_000.0, R2=51_000.0)
        self.allocator.targets([first, second], {}, 1.2)
        self.assertEqual(second.assigned_target_id, "R1")

    def test_new_targets_use_hungarian_costs_not_prior_fallback_hysteresis(self):
        first, second = self.fighter(), self.fighter("B2", north=50_000.0)
        for fighter in (first, second):
            self.observe(fighter, R1=10_000.0)
        self.allocator.targets([first, second], {}, 0.0)
        for fighter in (first, second):
            self.observe(fighter, R1=10_000.0, R2=51_000.0)
        self.allocator.targets([first, second], {}, 1.0)
        self.assertEqual((first.assigned_target_id, second.assigned_target_id), ("R1", "R2"))
        self.assertFalse(first.assignment_is_fallback)
        self.assertFalse(second.assignment_is_fallback)

    def test_disabling_assignment_clears_fallback_marker(self):
        fighter = self.fighter(remaining=0)
        self.observe(fighter, R1=10_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.config["enabled"] = False
        self.allocator.targets([fighter], {}, 0.1)
        self.assertIsNone(fighter.assigned_target_id)
        self.assertFalse(fighter.assignment_is_fallback)

    def test_fallback_does_not_bypass_value_distance_envelope_or_cooldown(self):
        fighter = self.fighter(remaining=1)
        self.config["constraints"]["max_shooters_per_target"] = 0
        self.observe(fighter, R1=75_000.0)
        self.allocator.targets([fighter], {}, 0.0)
        self.assertTrue(fighter.assignment_is_fallback)
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        far = self.track("R1", 75_000.0)
        rejected = evaluate_launch_condition(far, 1, 0, False)
        self.assertFalse(rejected.is_authorized)
        self.assertIsNone(fighter.launcher.try_launch(0.0, own, far, rejected))
        close = self.track("R1", 10_000.0)
        accepted = evaluate_launch_condition(close, 1, 0, False)
        fighter.launcher.next_launch_time = 5.0
        self.assertIsNone(fighter.launcher.try_launch(4.99, own, close, accepted))
        outside = self.track("R1", 80_001.0)
        self.assertIsNone(fighter.launcher.try_launch(5.0, own, outside, accepted))
        self.assertEqual(fighter.launcher.remaining, 1)
        self.assertIsNotNone(fighter.launcher.try_launch(5.0, own, close, accepted))
        self.assertEqual(fighter.launcher.remaining, 0)


class LookDownClutterTests(unittest.TestCase):
    def own(self, altitude=9000.0):
        return KinematicState(
            "own", np.array([0.0, 0.0, -altitude]),
            np.array([250.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
        )

    def target(self, own, radial_speed, down=1000.0):
        delta = np.array([10_000.0, 0.0, down])
        los = delta / np.linalg.norm(delta)
        return KinematicState(
            "target", own.position_ned_m + delta,
            own.velocity_ned_mps + radial_speed * los, -own.forward_ned,
        )

    def test_look_down_rejects_slow_radial_both_signs_not_fast_closing(self):
        own, radar = self.own(), FireControlRadar()
        threshold = 0.04 * F16Tables.speed_of_sound(9000.0)
        for factor in (-2.0, -0.5, 0.0, 0.5, 2.0):
            with self.subTest(factor=factor):
                tracks = radar.scan(own, [self.target(own, factor * threshold)])
                self.assertEqual(bool(tracks), abs(factor) >= 1.0)

    def test_threshold_uses_own_local_sound_speed(self):
        radar = FireControlRadar()
        low, high = self.own(0.0), self.own(12_000.0)
        radial = 0.02 * (F16Tables.speed_of_sound(0.0) + F16Tables.speed_of_sound(12_000.0))
        self.assertFalse(radar.scan(low, [self.target(low, radial)]))
        self.assertTrue(radar.scan(high, [self.target(high, radial)]))

    def test_look_up_does_not_apply_clutter_notch(self):
        own = self.own()
        self.assertTrue(FireControlRadar().scan(own, [self.target(own, 0.0, down=-1000.0)]))

    def test_numeric_threshold_override_is_respected(self):
        own, radar = self.own(), FireControlRadar()
        radar.ground_clutter_radial_speed_mps = 100.0
        self.assertFalse(radar.scan(own, [self.target(own, -50.0)]))
        self.assertTrue(radar.scan(own, [self.target(own, -150.0)]))

    def test_existing_missile_envelope_constants_are_preserved(self):
        self.assertEqual(AmraamLauncher.missile_count, 6)
        self.assertEqual(Amraam.seeker_range_m, 15_000.0)
        self.assertEqual(Amraam.seeker_half_angle_rad, math.radians(60.0))
        self.assertEqual(Amraam.kill_range_m, 15.0)
        self.assertEqual(AmraamLauncher.launch_range_m, 80_000.0)


if __name__ == "__main__":
    unittest.main()
