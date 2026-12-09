import math
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from control import (G, INSTANTANEOUS_ACTIONS, KNOT_MPS, apply_actions,
                     calibrated_airspeed_knots, fighter_controls, turn_load_limits)
from f16_tables import F16Tables as P
from fighter6dof import Fighter6DOF
from frames import euler_from_quat, quat_normalize
from integrator import rk4_step
from trim import trim_f16


class MilTurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16(30000, .9)

    def fighter(self, trim=None, action="CIRCLE"):
        trim = trim or self.trim
        return SimpleNamespace(
            state=trim["state"].copy(), control_actions=(action,),
            control_anchor=(0., -trim["state"][8], trim["V_target_mps"]),
            heading_command_rad=math.pi / 2,
            altitude_command_m=-trim["state"][8],
            speed_command_mps=trim["V_target_mps"], fuel_remaining_s=1000.,
            minimum_altitude_m=500., assigned_target_id=None,
            guidance_target_id=None, awacs_estimates={}, mws=SimpleNamespace(alerts=[]),
        )

    def integrate(self, fighter, seconds, trim=None, dt=.01):
        trim = trim or self.trim
        model = Fighter6DOF()
        max_g, max_alpha, min_altitude = 0., 0., float("inf")
        for step in range(round(seconds / dt)):
            fighter.heading_command_rad = euler_from_quat(fighter.state[9:13])[2] + math.pi / 2
            controls = fighter_controls(fighter, trim)
            self.assertTrue(np.isfinite(controls).all())
            self.assertLessEqual(controls[3], P.mil_throttle)
            fighter.state = rk4_step(model.derivatives, step * dt, fighter.state, dt, controls)
            fighter.state[9:13] = quat_normalize(fighter.state[9:13])
            _, _, info = model.forces_moments(fighter.state, controls)
            actual_g = info["qbar"] * P.S * info["cl"] / (P.mass_kg * G)
            sustained, instantaneous = turn_load_limits(fighter.state)
            limit = instantaneous if INSTANTANEOUS_ACTIONS.intersection(
                fighter.control_actions) else sustained
            self.assertLessEqual(actual_g, limit + .2)
            self.assertLessEqual(actual_g, P.max_g)
            max_g = max(max_g, actual_g)
            max_alpha = max(max_alpha, math.degrees(info["alpha"]))
            min_altitude = min(min_altitude, -fighter.state[8])
        self.assertTrue(np.isfinite(fighter.state).all())
        self.assertAlmostEqual(np.linalg.norm(fighter.state[9:13]), 1.)
        self.assertLess(np.max(np.abs(fighter.state[3:6])), 1.)
        return max_g, max_alpha, min_altitude

    def test_instantaneous_is_existing_lift_and_structural_limit(self):
        for altitude, speed in ((500, 450), (9000, 275), (20000, 80), (500, 0)):
            state = self.trim["state"].copy()
            state[:3] = [speed, 0, 0]
            state[8] = -altitude
            sustained, instantaneous = turn_load_limits(state)
            qs = .5 * P.rho(altitude) * speed ** 2 * P.S
            expected = min(P.max_g, qs * P.cl(math.radians(P.max_aoa_deg),
                                            P.mach(speed, altitude)) / (P.mass_kg * G))
            self.assertAlmostEqual(instantaneous, expected)
            self.assertTrue(0 <= sustained <= instantaneous)
        self.assertLess(turn_load_limits(state)[1], 1.)

    def test_sustained_solves_mil_drag_and_body_lift_work(self):
        state = self.trim["state"]
        sustained, instantaneous = turn_load_limits(state)
        self.assertLess(sustained, instantaneous)
        speed = np.linalg.norm(state[:3])
        qs = .5 * P.rho(-state[8]) * speed ** 2 * P.S
        mach = P.mach(speed, -state[8])
        cl = sustained * P.mass_kg * G / qs
        factor = max(.75, 1 - .25 * max(mach - .8, 0) / .4)
        alpha = math.radians((cl / factor - .2) / .095)
        self.assertAlmostEqual(qs * (P.cd(cl, mach) + cl * math.tan(alpha)),
                               P.mil_thrust_n, places=3)

    def test_cas_is_compressible_and_sea_level_calibrated(self):
        for mach in (.3, .9, 1., 1.5):
            speed = mach * P.speed_of_sound(0)
            self.assertAlmostEqual(calibrated_airspeed_knots(speed, 0), speed / KNOT_MPS)
        altitude, speed = 10000., 280.
        mach = P.mach(speed, altitude)
        p_ratio = P.rho(altitude) * P.speed_of_sound(altitude) ** 2 / (
            P.rho(0) * P.speed_of_sound(0) ** 2)
        qc_ratio = p_ratio * ((1 + .2 * mach ** 2) ** 3.5 - 1)
        expected = P.speed_of_sound(0) * math.sqrt(5 * ((1 + qc_ratio) ** (2 / 7) - 1)) / KNOT_MPS
        self.assertAlmostEqual(calibrated_airspeed_knots(speed, altitude), expected)
        equivalent_knots = speed * math.sqrt(P.rho(altitude) / P.rho(0)) / KNOT_MPS
        self.assertGreater(abs(expected - equivalent_knots), 5)
        self.assertAlmostEqual(calibrated_airspeed_knots(self.trim["state"]),
                               calibrated_airspeed_knots(self.trim["V_target_mps"], -self.trim["state"][8]))

    def test_all_actions_cap_throttle_at_mil_and_empty_fuel_at_zero(self):
        for action in ("TRACK", "CIRCLE", "TURN_AGAINST_MISSILE", "TURN_AGAINST_FIGHTER", "ACCELERATE",
                       "OFFSET_RIGHT_30", *INSTANTANEOUS_ACTIONS):
            fighter = self.fighter(action=action)
            fighter.speed_command_mps = 450
            with self.subTest(action=action):
                self.assertLessEqual(fighter_controls(fighter, self.trim)[3], P.mil_throttle)
                fighter.fuel_remaining_s = 0
                self.assertEqual(fighter_controls(fighter, self.trim)[3], 0)

    def test_low_speed_recovery_command_is_bounded_by_altitude_floor(self):
        defaults = dict(minimum_altitude_m=500, maximum_altitude_m=20000,
                        minimum_speed_mps=80, maximum_speed_mps=450, altitude_step_m=1000)
        for knots, should_descend in ((299, True), (301, False)):
            fighter = self.fighter()
            fighter.state[8] = -600
            lo, hi = 0., 300.
            for _ in range(40):
                speed = .5 * (lo + hi)
                if calibrated_airspeed_knots(speed, 600) < knots:
                    lo = speed
                else:
                    hi = speed
            fighter.state[:3] = [.5 * (lo + hi), 0, 0]
            trim = dict(self.trim, state=fighter.state.copy())
            apply_actions(fighter, ("FLY_STRAIGHT",), [], trim, defaults)
            self.assertEqual(fighter.altitude_command_m, 500 if should_descend else 600)
            if should_descend:
                self.assertEqual(fighter_controls(fighter, trim)[3], P.mil_throttle)

    def test_low_envelope_unloads_without_artificial_one_g_floor(self):
        fighter = self.fighter()
        fighter.state[:3] = [80, 0, 0]
        fighter.state[8] = -20000
        sustained, instantaneous = turn_load_limits(fighter.state)
        self.assertLess(sustained, 1)
        self.assertLess(instantaneous, 1)
        controls = fighter_controls(fighter, self.trim)
        self.assertAlmostEqual(controls[1], 0.)
        self.assertTrue(np.isfinite(controls).all())

    def test_minimum_speed_uses_local_mach_with_mps_fallback(self):
        defaults = dict(minimum_altitude_m=500, maximum_altitude_m=20000,
                        minimum_speed_mach=.25, minimum_speed_mps=150,
                        maximum_speed_mps=450, altitude_step_m=1000)
        for altitude in (500, 10000, 20000):
            fighter = self.fighter()
            fighter.state[8] = -altitude
            trim = dict(self.trim, V_target_mps=10.)
            apply_actions(fighter, ("FLY_STRAIGHT",), [], trim, defaults)
            self.assertAlmostEqual(fighter.speed_command_mps,
                                   .25 * P.speed_of_sound(altitude))
        del defaults["minimum_speed_mach"]
        apply_actions(fighter, ("FLY_STRAIGHT",), [], trim, defaults)
        self.assertEqual(fighter.speed_command_mps, 150)

    def test_sustained_turn_preserves_speed_and_emergency_spends_energy(self):
        ordinary = self.fighter()
        emergency = self.fighter(action="MISSILE_BREAK_RIGHT")
        ordinary_g, ordinary_alpha, _ = self.integrate(ordinary, 120)
        emergency_g, emergency_alpha, _ = self.integrate(emergency, 120)
        self.assertGreater(np.linalg.norm(ordinary.state[:3]), .97 * self.trim["V_target_mps"])
        self.assertGreater(emergency_g, ordinary_g + 1.)
        self.assertLess(np.linalg.norm(emergency.state[:3]), np.linalg.norm(ordinary.state[:3]))
        self.assertLess(ordinary_alpha, P.max_aoa_deg)
        self.assertLess(emergency_alpha, P.max_aoa_deg)
        self.assertLess(emergency_g, P.max_g)

    def test_out_turn_actions_use_maximum_mil_sustained_bank_load(self):
        for action in ("TURN_AGAINST_FIGHTER", "TURN_AGAINST_MISSILE"):
            fighter = self.fighter(action=action)
            sustained, _ = turn_load_limits(fighter.state)
            bank_load = sustained
            bank_limit = math.acos(1 / bank_load) if bank_load > 1 else 0.
            self.assertNotIn(action, INSTANTANEOUS_ACTIONS)
            self.assertGreater(bank_limit, 0)
            self.assertLessEqual(fighter_controls(fighter, self.trim)[3], P.mil_throttle)

    def test_out_bank_does_not_override_floor_recovery(self):
        for action in ("TURN_AGAINST_FIGHTER", "TURN_AGAINST_MISSILE"):
            with self.subTest(action=action):
                fighter = self.fighter(action=action)
                fighter.state[8] = -550
                fighter.state[9:13] = Rotation.from_euler(
                    "ZYX", [0., math.radians(-10), 0.]
                ).as_quat(scalar_first=True)
                fighter.altitude_command_m = 500
                controls = fighter_controls(fighter, self.trim)
                self.assertAlmostEqual(controls[1], 0.)

    def test_high_qbar_and_recovery_descent_remain_stable(self):
        trim = trim_f16(5000, .5)
        fighter = self.fighter(trim, "EMERGENCY_LEFT_OFFSET_DESCEND")
        max_g, max_alpha, min_altitude = self.integrate(fighter, 120, trim)
        self.assertLess(max_g, P.max_g)
        self.assertLess(max_alpha, P.max_aoa_deg)
        self.assertGreaterEqual(min_altitude, 500)
        high_trim = trim_f16(5000, .8)
        high_fighter = self.fighter(high_trim)
        self.integrate(high_fighter, 5, high_trim)
        fast_trim = trim_f16(600 / .3048, P.mach(450, 600))
        fast_fighter = self.fighter(fast_trim, "MISSILE_BREAK_RIGHT")
        max_g, _, _ = self.integrate(fast_fighter, 5, fast_trim, dt=.005)
        self.assertLess(max_g, P.max_g)
        fast_trim = trim_f16(3000 / .3048, P.mach(450, 3000))
        fast_fighter = self.fighter(fast_trim, "MISSILE_BREAK_LEFT")
        max_g, _, _ = self.integrate(fast_fighter, 20, fast_trim, dt=.005)
        self.assertGreater(max_g, 8)
        self.assertLess(max_g, P.max_g)


if __name__ == "__main__":
    unittest.main()
