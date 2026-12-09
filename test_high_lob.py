import math
import unittest
from dataclasses import replace

import numpy as np

from combat import (
    Amraam,
    AmraamLauncher,
    KinematicState,
    LaunchAssessment,
    RadarTrack,
    evaluate_launch_condition,
    high_lob_pitch_rad,
)


class HighLobEquationTests(unittest.TestCase):
    def test_distance_conversion_and_cap(self):
        for distance_km, degrees in (
            (0, 0), (20, 11.25), (60, 33.75), (80, 45),
        ):
            with self.subTest(distance_km=distance_km):
                self.assertAlmostEqual(
                    high_lob_pitch_rad(0.0, distance_km * 1000.0),
                    math.radians(degrees),
                )

    def test_expected_elevation_floor_and_ceiling(self):
        for expected, distance, result in (
            (15, 20_000, 15), (29, 40_000, 29), (55, 0, 45),
            (-10, 0, 0), (-10, 20_000, 11.25), (10, 80_000, 45),
        ):
            with self.subTest(expected=expected, distance=distance):
                self.assertAlmostEqual(
                    high_lob_pitch_rad(math.radians(expected), distance),
                    math.radians(result),
                )

    def test_invalid_inputs(self):
        for pitch, distance in (
            (math.nan, 0), (math.inf, 0), (-math.inf, 0),
            (0, -1), (0, math.nan), (0, math.inf), (0, -math.inf),
        ):
            with self.subTest(pitch=pitch, distance=distance):
                with self.assertRaises(ValueError):
                    high_lob_pitch_rad(pitch, distance)


class HighLobLaunchTests(unittest.TestCase):
    def setUp(self):
        heading, pitch = math.radians(70), math.radians(-5)
        self.own = KinematicState(
            "own", np.array([100., 200., -9000.]), np.array([170., 220., 15.]),
            np.array([math.cos(pitch) * math.cos(heading),
                      math.cos(pitch) * math.sin(heading), -math.sin(pitch)]),
        )
        self.target = KinematicState(
            "target", self.own.position_ned_m + np.array([20_000., 0., 0.]),
            np.array([-250., 0., 0.]), np.array([-1., 0., 0.]),
        )

    def missile(self, target=None, **kwargs):
        # Keep the original six positional arguments supported.
        return Amraam("missile", "own", "target", self.own,
                      self.target if target is None else target, 0., **kwargs)

    def track(self, distance=20_000., pitch=0., yaw=0.):
        return RadarTrack(
            "target", distance, np.array([1., 0., 0.]),
            self.own.position_ned_m + np.array([distance, 0., 0.]),
            self.target.velocity_ned_mps.copy(), pitch, yaw,
        )

    def test_launch_inherits_aircraft_velocity_and_motor_accelerates_over_time(self):
        before = [value.copy() for value in (
            self.own.position_ned_m, self.own.velocity_ned_mps, self.own.forward_ned,
        )]
        missile = self.missile(high_lob=False)
        np.testing.assert_array_equal(missile.velocity_ned_mps, before[1])
        np.testing.assert_array_equal(missile.position_ned_m, before[0])
        self.assertFalse(np.shares_memory(missile.position_ned_m, self.own.position_ned_m))
        initial_speed = float(np.linalg.norm(missile.velocity_ned_mps))
        missile.step(0.05, 0.05, self.target, None)
        self.assertGreater(float(np.linalg.norm(missile.velocity_ned_mps)), initial_speed)
        self.assertLess(missile.propellant_remaining_kg, missile.propellant_mass_kg)
        self.assertLess(missile.mass_kg, missile.initial_mass_kg)
        for original, actual in zip(before, (
            self.own.position_ned_m, self.own.velocity_ned_mps, self.own.forward_ned,
        )):
            np.testing.assert_array_equal(actual, original)

    def test_boost_sustain_profile_and_burnout(self):
        total_impulse = (
            Amraam.propellant_mass_kg * Amraam.specific_impulse_s * 9.80665
        )
        boost_impulse = (
            Amraam.motor_thrust_n(0.0) * Amraam.boost_duration_s
        )
        sustain_impulse = (
            Amraam.motor_thrust_n(Amraam.boost_duration_s)
            * (Amraam.burn_duration_s - Amraam.boost_duration_s)
        )
        self.assertGreater(Amraam.motor_thrust_n(0.0),
                           Amraam.motor_thrust_n(Amraam.boost_duration_s))
        self.assertAlmostEqual(boost_impulse + sustain_impulse, total_impulse)
        self.assertEqual(Amraam.motor_thrust_n(Amraam.burn_duration_s), 0.0)

        missile = self.missile(high_lob=False)
        step_count = round(Amraam.burn_duration_s / 0.05)
        for index in range(1, step_count + 1):
            missile.step(0.05, index * 0.05, self.target, None)
        mass_after_burn = missile.mass_kg
        self.assertAlmostEqual(missile.propellant_remaining_kg, 0.0)
        missile.step(0.05, Amraam.burn_duration_s + 0.05, self.target, None)
        self.assertEqual(missile.mass_kg, mass_after_burn)

    def test_long_range_flight_approximates_reference_speed_and_altitude(self):
        launcher = KinematicState(
            "own", np.array([0., 0., -12_000.]), np.array([300., 0., 0.]),
            np.array([1., 0., 0.]),
        )
        # Use a level, stationary target at the 80 km launch limit as the reference case.
        target = KinematicState(
            "target", np.array([80_000., 0., -12_000.]), np.zeros(3),
            np.array([1., 0., 0.]),
        )
        missile = Amraam("missile", "own", "target", launcher, target, 0., high_lob=True)
        samples = {}
        peak_altitude = (-float("inf"), 0.)
        for index in range(1, 1601):
            time_s = index * 0.05
            missile.step(0.05, time_s, target, None)
            altitude = -float(missile.position_ned_m[2])
            speed = float(np.linalg.norm(missile.velocity_ned_mps))
            if altitude > peak_altitude[0]:
                peak_altitude = (altitude, time_s)
            if index in (160, 500, 1600):
                samples[round(time_s)] = (altitude, speed)

        self.assertAlmostEqual(missile.launch_pitch_rad, math.radians(45.))
        self.assertAlmostEqual(samples[8][1], 1150., delta=100.)
        self.assertAlmostEqual(samples[25][0], 19_600., delta=1_500.)
        self.assertGreater(peak_altitude[0], 18_500.)
        self.assertLess(peak_altitude[0], 21_500.)
        self.assertGreater(peak_altitude[1], 20.)
        self.assertLess(peak_altitude[1], 35.)
        self.assertAlmostEqual(samples[80][0], 12_200., delta=1_500.)
        self.assertAlmostEqual(samples[80][1], 540., delta=100.)

    def test_seeker_loss_returns_to_midcourse_and_clears_warning(self):
        missile = self.missile(high_lob=False)
        close_target = replace(
            self.target,
            position_ned_m=self.own.position_ned_m + np.array([10_000., 0., 0.]),
        )
        missile.step(0.05, 0.05, close_target, None)
        self.assertTrue(missile.seeker_locked)
        self.assertEqual(missile.mode, "terminal")
        distant_target = replace(
            close_target,
            position_ned_m=self.own.position_ned_m + np.array([20_000., 0., 0.]),
        )
        missile.step(0.05, 0.10, distant_target, None)
        self.assertFalse(missile.seeker_locked)
        self.assertEqual(missile.mode, "midcourse")

    def test_unpowered_flight_loses_speed_to_drag_and_falls_under_gravity(self):
        missile = self.missile(high_lob=False)
        missile.velocity_ned_mps = np.array([1000., 0., 0.])
        missile.propellant_remaining_kg = 0.0
        missile.mass_kg -= missile.propellant_mass_kg
        target = replace(self.target, velocity_ned_mps=np.array([1000., 0., 0.]))

        missile.step(0.05, Amraam.burn_duration_s + 0.05, target, None)

        self.assertLess(missile.velocity_ned_mps[0], 1000.)
        self.assertGreater(missile.velocity_ned_mps[2], 0.)

    def test_expected_pitch_is_target_ned_elevation_and_range_is_slant(self):
        for elevation_deg, distance in ((20., 20_000.), (-10., 60_000.), (40., 20_000.)):
            with self.subTest(elevation=elevation_deg):
                elevation = math.radians(elevation_deg)
                delta = distance * np.array([math.cos(elevation), 0., -math.sin(elevation)])
                target = replace(self.target, position_ned_m=self.own.position_ned_m + delta)
                missile = self.missile(target, high_lob=True)
                self.assertAlmostEqual(
                    missile.launch_pitch_rad, high_lob_pitch_rad(elevation, distance),
                )

    def test_default_motor_starts_at_inherited_aircraft_velocity(self):
        missile = self.missile(high_lob=False)
        self.assertFalse(missile.high_lob)
        np.testing.assert_array_equal(missile.velocity_ned_mps, self.own.velocity_ned_mps)
        self.assertIsNone(missile.thrust_direction_ned)
        self.assertAlmostEqual(missile.launch_pitch_rad, math.radians(-5))

    def test_try_launch_gates_and_configuration(self):
        self.assertTrue(AmraamLauncher("default").high_lob_enabled)
        for enabled in (True, False):
            with self.subTest(high_lob=enabled):
                launcher = AmraamLauncher("own")
                launcher.high_lob_enabled = enabled
                authorized = LaunchAssessment(1., 1., 1., 80_000., True)
                rejected = replace(authorized, is_authorized=False)
                invalid_tracks = (
                    None, self.track(80_001.), self.track(0.), self.track(-1.),
                    self.track(math.nan), self.track(math.inf),
                    self.track(pitch=math.radians(30.01)),
                    self.track(yaw=math.radians(60.01)),
                    self.track(pitch=math.nan), self.track(yaw=math.nan),
                )
                for track in invalid_tracks:
                    self.assertIsNone(launcher.try_launch(0., self.own, track, authorized))
                for time in (math.nan, math.inf, -math.inf, -1.):
                    self.assertIsNone(launcher.try_launch(time, self.own, self.track(), authorized))
                self.assertIsNone(launcher.try_launch(0., self.own, self.track(), rejected))
                self.assertEqual((launcher.remaining, launcher.next_launch_time, launcher._sequence),
                                 (6, 0., 0))
                track = self.track(pitch=math.radians(30), yaw=math.radians(60))
                assessment = evaluate_launch_condition(track, 6, 0, False)
                self.assertTrue(assessment.is_authorized)
                missile = launcher.try_launch(0., self.own, track, assessment)
                self.assertEqual(missile.high_lob, enabled)
                np.testing.assert_array_equal(missile.velocity_ned_mps, self.own.velocity_ned_mps)
                self.assertIsNone(launcher.try_launch(4.99, self.own, track, assessment))
                self.assertEqual((launcher.remaining, launcher.next_launch_time), (5, 5.))
                for time in (5., 10., 15., 20., 25.):
                    self.assertIsNotNone(launcher.try_launch(time, self.own, track, assessment))
                self.assertIsNone(launcher.try_launch(30., self.own, track, assessment))
                self.assertEqual((launcher.remaining, launcher._sequence), (0, 6))


if __name__ == "__main__":
    unittest.main()
