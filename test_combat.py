import math
import unittest
from dataclasses import replace

import numpy as np

from combat import (
    Amraam,
    AmraamLauncher,
    KinematicState,
    LaunchAssessment,
    MissileWarningSystem,
    RadarTrack,
    evaluate_launch_condition,
)
from environment import active_track_count


def make_track(distance, pitch=0.0, yaw=0.0):
    return RadarTrack(
        "target", distance, np.array([1.0, 0.0, 0.0]),
        np.array([distance, 0.0, -9000.0]), np.zeros(3), pitch, yaw,
    )


class LaunchScoringTests(unittest.TestCase):
    def test_image_equations_across_range_bands(self):
        for distance in (10_000.0, 19_999.0, 20_000.0, 59_999.0, 60_000.0, 80_000.0):
            for remaining in range(7):
                for tracking in range(5):
                    for danger in (0, 1):
                        with self.subTest(distance=distance, remaining=remaining,
                                          tracking=tracking, danger=danger):
                            result = evaluate_launch_condition(
                                make_track(distance), remaining, tracking, danger,
                            )
                            fire = min(1.0, 3.0 - 20.0 * distance / (9.0 * 80_000.0))
                            left = (remaining + 4.0) / 10.0
                            if distance >= 60_000.0:
                                saturation = 1.0 - tracking / 2.0
                            elif distance >= 20_000.0:
                                saturation = 1.2 - 2.0 * tracking / 5.0 + danger / 4.0
                            else:
                                saturation = 1.0 - tracking / 2.0 + danger
                            expected = fire * left * min(1.0, saturation) * 80_000.0
                            self.assertAlmostEqual(result.d_value_m, expected)
                            self.assertEqual(result.is_authorized,
                                             remaining > 0 and distance <= expected)

    def test_envelope_and_nonfinite_inputs(self):
        for track in (
            None, make_track(80_001.0), make_track(-1.0), make_track(0.0),
            make_track(math.nan), make_track(math.inf),
            make_track(10_000.0, pitch=math.radians(30.01)),
            make_track(10_000.0, yaw=math.radians(60.01)),
            make_track(10_000.0, yaw=math.nan),
        ):
            self.assertFalse(evaluate_launch_condition(track, 4, 0, True).is_authorized)
        edge = make_track(10_000.0, math.radians(30.0), math.radians(60.0))
        self.assertTrue(evaluate_launch_condition(edge, 4, 0, False).is_authorized)

    def test_invalid_counts(self):
        for remaining, tracking in ((-1, 0), (7, 0), (1.5, 0), (4, -1), (4, 0.5),
                                    (math.nan, 0), (4, math.inf)):
            with self.assertRaises(ValueError):
                evaluate_launch_condition(make_track(10_000.0), remaining, tracking, False)

    def test_tactical_launch_is_explicit_and_still_bounded(self):
        track = make_track(75_000.0)
        self.assertFalse(evaluate_launch_condition(track, 1, 2, False).is_authorized)
        self.assertTrue(evaluate_launch_condition(track, 1, 2, False, tactical=True).is_authorized)
        for remaining, tracking in ((0, 2), (1, 3)):
            self.assertFalse(evaluate_launch_condition(
                track, remaining, tracking, False, tactical=True,
            ).is_authorized)
        self.assertFalse(evaluate_launch_condition(
            replace(track, range_m=80_001.0), 4, 0, True, tactical=True,
        ).is_authorized)

    def test_tactical_saturation_cannot_be_bypassed_by_value_distance(self):
        track = make_track(10_000.0)
        value = evaluate_launch_condition(track, 6, 3, True)
        tactical = evaluate_launch_condition(track, 6, 3, True, tactical=True)
        self.assertTrue(value.is_authorized)
        self.assertFalse(tactical.is_authorized)
        self.assertEqual(tactical.d_value_m, value.d_value_m)
        for distance in (10_000, 45_000, 80_000):
            for tracking in range(4):
                for danger in (False, True):
                    with self.subTest(distance=distance, tracking=tracking, danger=danger):
                        result = evaluate_launch_condition(
                            make_track(distance), 1, tracking, danger, tactical=True)
                        self.assertEqual(result.is_authorized, tracking <= 2)

    def test_launcher_cooldown_inventory_and_physical_gate(self):
        launcher = AmraamLauncher("own")
        own = KinematicState("own", np.zeros(3), np.zeros(3), np.array([1.0, 0.0, 0.0]))
        track = make_track(10_000.0)
        assessment = evaluate_launch_condition(track, 6, 0, False)
        self.assertIsNotNone(launcher.try_launch(0.0, own, track, assessment))
        self.assertIsNone(launcher.try_launch(4.99, own, track, assessment))
        self.assertIsNone(launcher.try_launch(math.nan, own, track, assessment))
        forged = LaunchAssessment(1.0, 1.0, 1.0, 100_000.0, True)
        self.assertIsNone(launcher.try_launch(5.0, own, make_track(90_000.0), forged))
        self.assertEqual(launcher.remaining, 5)
        for time in (5.0, 10.0, 15.0, 20.0, 25.0):
            self.assertIsNotNone(launcher.try_launch(time, own, track, assessment))
        self.assertEqual(launcher.remaining, 0)
        self.assertIsNone(launcher.try_launch(30.0, own, track, assessment))


class MissileMissTests(unittest.TestCase):
    def setUp(self):
        self.own = KinematicState(
            "own", np.array([0., 0., -9000.]), np.array([300., 0., 0.]),
            np.array([1., 0., 0.]))
        self.target = replace(self.own, identifier="target",
                              position_ned_m=np.array([1000., 0., -9000.]))
        self.missile = Amraam("missile", "own", "target", self.own, self.target,
                             0., high_lob=False)
        self.mws = MissileWarningSystem()

    def acquire(self):
        self.missile.step(.05, .05, self.target, None)
        self.assertTrue(self.missile.seeker_locked)
        self.assertTrue(self.mws.update("target", [self.missile]))

    def test_acquired_target_leaving_cone_is_permanently_missed(self):
        for direction in (np.array([0., 1., 0.]), np.array([-1., 0., 0.])):
            with self.subTest(direction=direction):
                self.setUp()
                self.acquire()
                target = replace(self.target, position_ned_m=(
                    self.missile.position_ned_m + 1000 * direction))
                self.missile.step(.05, .1, target, None)
                self.assertEqual(self.missile.mode, "miss")
                self.assertFalse(self.missile.active)
                self.assertFalse(self.missile.seeker_locked)
                self.assertFalse(self.missile.destroyed_target)
                self.assertEqual(self.mws.update("target", [self.missile]), [])
                self.assertEqual(active_track_count([self.missile], "target"), 0)
        position = self.missile.position_ned_m.copy()
        velocity = self.missile.velocity_ned_mps.copy()
        target = replace(self.target, position_ned_m=position.copy())
        self.missile.step(.05, 100., target, None)
        np.testing.assert_array_equal(self.missile.position_ned_m, position)
        np.testing.assert_array_equal(self.missile.velocity_ned_mps, velocity)
        self.assertEqual(self.missile.mode, "miss")
        self.assertFalse(self.missile.destroyed_target)

    def test_midcourse_outside_cone_does_not_miss_before_acquisition(self):
        target = replace(self.target, position_ned_m=np.array([0., 20000., -9000.]))
        self.missile.step(.05, .05, target, None)
        self.assertTrue(self.missile.active)
        self.assertFalse(self.missile.seeker_locked)
        self.assertEqual(self.missile.mode, "midcourse")

    def test_range_loss_clears_warning_but_only_cone_exit_confirms_miss(self):
        self.acquire()
        target = replace(self.target, position_ned_m=np.array([20000., 0., -9000.]))
        self.missile.step(.05, .1, target, None)
        self.assertTrue(self.missile.active)
        self.assertFalse(self.missile.seeker_locked)
        self.assertFalse(self.mws.update("target", [self.missile]))
        target = replace(target, position_ned_m=np.array([0., 20000., -9000.]))
        self.missile.step(.05, .15, target, None)
        self.assertEqual(self.missile.mode, "miss")
        self.assertFalse(self.missile.active)

    def test_cone_boundary_and_elevation(self):
        self.acquire()
        self.missile.velocity_ned_mps = np.array([300., 0., 0.])
        for degrees, expected in ((59.999, True), (60., True), (60.001, False)):
            for vertical in (False, True):
                with self.subTest(degrees=degrees, vertical=vertical):
                    angle = math.radians(degrees)
                    offset = np.array([math.cos(angle), math.sin(angle), 0.])
                    if vertical:
                        offset = offset[[0, 2, 1]]
                    target = replace(self.target, position_ned_m=(
                        self.missile.position_ned_m + 1000 * offset))
                    self.assertEqual(self.missile._seeker_can_lock(target), expected)

    def test_post_move_cone_exit_clears_warning_in_same_step(self):
        self.target = replace(self.target, position_ned_m=np.array([25., 35., -9000.]))
        self.missile.step(.05, .05, self.target, None)
        self.assertGreater(self.missile.target_range_m, self.missile.kill_range_m)
        self.assertEqual(self.missile.mode, "miss")
        self.assertFalse(self.missile.active)
        self.assertFalse(self.missile.seeker_locked)
        self.assertFalse(self.mws.update("target", [self.missile]))

    def test_endpoint_hit_takes_priority_over_post_move_cone_exit(self):
        self.target = replace(self.target, position_ned_m=np.array([20., 0., -9000.]))
        self.missile.step(.05, .05, self.target, None)
        self.assertEqual(self.missile.mode, "hit")
        self.assertTrue(self.missile.destroyed_target)
        self.assertFalse(self.missile.active)

    def test_live_missile_still_warns_when_another_misses(self):
        self.acquire()
        other = Amraam("other", "own", "target", self.own, self.target, 0.,
                       high_lob=False)
        other.step(.05, .05, self.target, None)
        target = replace(self.target, position_ned_m=np.array([-1000., 0., -9000.]))
        self.missile.step(.05, .1, target, None)
        alerts = self.mws.update("target", [self.missile, other])
        self.assertEqual([alert["missile_id"] for alert in alerts], ["other"])


if __name__ == "__main__":
    unittest.main()
