import math
import unittest
from types import SimpleNamespace

import numpy as np

from combat import RadarTrack, aircraft_kinematics
from control import apply_actions, fighter_controls, turn_heading_error, turn_in_progress
from decision import Doctrine, FighterDecision
from environment import ScenarioEnvironment
from geometry import choose_turn
from main import build_fighter
from observation import EnemyAircraftState, MissileWarning
from trim import trim_f16


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16(alt_ft=30000, mach=.9)

    def fighter(self, identifier, side, north=0, east=0, heading=0, role="MAV"):
        return build_fighter(identifier, side, f"F-16 {role}", self.trim,
                             north, east, heading, side)

    def test_red_awacs_cues_attack_beyond_fcr_without_authorizing_launch(self):
        red = self.fighter("R1", "Red", heading=math.pi)
        red.initial_state = "ATTACK"
        visible = self.fighter("B1", "Blue", north=-120000)
        hidden = self.fighter("B2", "Blue", north=-151000)
        env = ScenarioEnvironment([red, visible, hidden], self.trim)

        self.assertEqual(env.tracks["R1"], [])
        self.assertEqual([(item.identifier, item.source) for item in red.observation.sef],
                         [("B1", "awacs")])
        self.assertEqual(red.assigned_target_id, "B1")
        self.assertIsNone(red.radar.hard_lock_target_id)
        self.assertFalse(visible.rwr.lock_alert)

        env.step()
        decision = next(result for _, identifier, result in env.last_decisions
                        if identifier == "R1")
        self.assertIn("AWACS_DETECTS_ENEMY", decision.events)
        self.assertIn("BEYOND_PHASE_1", decision.conditions)
        self.assertEqual(decision.rule_id, "R011")
        self.assertEqual(decision.actions, ("TRACK",))
        self.assertFalse(decision.fired)

    def test_rwr_requires_assigned_target_hard_lock_not_fcr_detection_alone(self):
        blue = self.fighter("B1", "Blue")
        red = self.fighter("R1", "Red", north=30000, heading=math.pi)
        env = ScenarioEnvironment([blue, red], self.trim)
        blue.assigned_target_id = None
        red.assigned_target_id = None

        env.refresh_sensors()
        self.assertTrue(env.tracks["R1"])
        self.assertFalse(blue.rwr.lock_alert)

        red.assigned_target_id = "B1"
        env.refresh_sensors()
        self.assertEqual(red.radar.hard_lock_target_id, "B1")
        self.assertTrue(blue.rwr.lock_alert)
        self.assertEqual(blue.rwr.locking_emitter_id, "R1")

    def test_four_sets_encode_friendly_enemy_and_missile_states(self):
        own = self.fighter("B1", "Blue")
        ally = self.fighter("B2", "Blue", 500, role="UAV")
        visible = self.fighter("R1", "Red", 30000, heading=math.pi)
        awacs_only = self.fighter("R2", "Red", -120000)
        hidden = self.fighter("R3", "Red", -200000)
        doctrine = Doctrine()
        doctrine.data["simulation"]["awacs_position_sigma_m"] = 0
        doctrine.data["simulation"]["awacs_velocity_sigma_mach"] = 0
        env = ScenarioEnvironment([own, ally, visible, awacs_only, hidden], self.trim,
                                  doctrine=doctrine)
        observation = own.observation

        self.assertEqual([item.identifier for item in observation.sff], ["B1", "B2"])
        own_record = next(item for item in observation.sff if item.identifier == "B1")
        self.assertEqual(own_record.position_ned_m.tolist(), own.state[6:9].tolist())
        self.assertEqual(len(own_record.attitude_ypr_rad), 3)
        self.assertTrue(own_record.fuel_remaining_lb > 0)
        self.assertEqual(own_record.missiles_remaining, own.launcher.remaining)
        self.assertFalse(own_record.radar_warning)
        self.assertFalse(own_record.missile_warning)
        ally_record = next(item for item in observation.sff if item.identifier == "B2")
        self.assertAlmostEqual(np.linalg.norm(ally_record.position_ned_m - own.state[6:9]), 500)
        self.assertTrue(ally_record.radar_warning)

        self.assertEqual([(item.identifier, item.source) for item in observation.sef],
                         [("R1", "fcr+awacs"), ("R2", "awacs")])
        self.assertAlmostEqual(np.linalg.norm(observation.sef[0].position_ned_m -
                                              own.state[6:9]), 30000)
        self.assertEqual(observation.sef[0].observed_at_s, 0.)
        self.assertNotIn("R3", [item.identifier for item in observation.sef])

        friendly_missile = SimpleNamespace(
            identifier="B2-1", launcher_id="B2", target_id="R1", active=True,
            seeker_locked=False, mode="midcourse", guidance_provider_id="B1",
            position_ned_m=ally.state[6:9].copy(),
            velocity_ned_mps=np.array([400., 0., 0.]),
        )
        incoming = SimpleNamespace(
            identifier="R1-1", launcher_id="R1", target_id="B1", active=True,
            seeker_locked=True, mode="terminal", target_range_m=1000.,
            target_line_of_sight_ned=np.array([-1., 0., 0.]),
            position_ned_m=own.state[6:9] + np.array([1000., 0., 0.]),
            velocity_ned_mps=np.array([-400., 0., 0.]),
        )
        undetected = SimpleNamespace(
            identifier="R2-1", launcher_id="R2", target_id="B2", active=True,
            seeker_locked=False, mode="midcourse",
            position_ned_m=awacs_only.state[6:9],
            velocity_ned_mps=np.array([400., 0., 0.]),
        )
        env.missiles.extend((friendly_missile, incoming, undetected))
        env.time_s = 1.
        env.refresh_sensors()
        observation = own.observation
        self.assertEqual(len(observation.sfm), 1)
        missile_record = observation.sfm[0]
        self.assertEqual((missile_record.launcher_id, missile_record.identifier,
                          missile_record.target_id, missile_record.guidance_aircraft_id),
                         ("B2", "B2-1", "R1", "B1"))
        np.testing.assert_array_equal(missile_record.velocity_ned_mps, [400., 0., 0.])
        self.assertEqual(missile_record.attitude_ypr_rad, (0., 0., 0.))
        self.assertFalse(missile_record.terminal_guidance)
        self.assertEqual(len(observation.sem), 1)
        warning = observation.sem[0]
        self.assertEqual(warning.missile_id, "R1-1")
        self.assertEqual(warning.distance_m, 1000)
        self.assertAlmostEqual(warning.azimuth_rad, 0)
        self.assertAlmostEqual(warning.elevation_rad, 0, places=1)
        self.assertEqual(observation.sef[1].observed_at_s, 0.)

        friendly_missile.mode = "terminal"
        env.refresh_observations()
        self.assertTrue(own.observation.sfm[0].terminal_guidance)
        ally.alive = False
        visible.alive = False
        incoming.seeker_locked = False
        env.refresh_sensors()
        self.assertEqual([item.identifier for item in own.observation.sff], ["B1"])
        self.assertNotIn("R1", [item.identifier for item in own.observation.sef])
        self.assertFalse(own.observation.sem)
        self.assertIsNone(ally.observation)

    def test_mws_angles_are_relative_to_aircraft_attitude(self):
        fighter = self.fighter("B1", "Blue", heading=math.pi / 2)
        enemy = self.fighter("R1", "Red", north=30000)
        env = ScenarioEnvironment([fighter, enemy], self.trim)
        fighter.mws.alerts = [{
            "missile_id": "M1", "range_m": 2000.,
            "direction_ned": np.array([-1., 0., 0.]),
        }]
        env.refresh_observations()
        warning = fighter.observation.sem[0]
        self.assertAlmostEqual(warning.distance_m, 2000)
        self.assertAlmostEqual(warning.azimuth_rad, -math.pi / 2, places=6)
        self.assertAlmostEqual(warning.elevation_rad, 0.)

    def test_launch_observation_refreshes_friendly_missile_set(self):
        own = self.fighter("B1", "Blue")
        ally = self.fighter("B2", "Blue", 500)
        enemy = self.fighter("R1", "Red", 30000)
        env = ScenarioEnvironment([own, ally, enemy], self.trim)
        own.state[6] += 100
        missile = SimpleNamespace(
            identifier="B2-1", launcher_id="B2", target_id="R1", active=True,
            seeker_locked=False, mode="midcourse", guidance_provider_id="B1",
            position_ned_m=ally.state[6:9].copy(),
            velocity_ned_mps=np.array([400., 0., 0.]),
        )
        env.missiles.append(missile)
        env.refresh_sensors()
        np.testing.assert_array_equal(own.observation.own_state, own.state)
        self.assertEqual(own.observation.sfm[0].identifier, "B2-1")

    def test_additional_contacts_influence_turn_selection_and_seca(self):
        fighter = self.fighter("B1", "Blue")
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        altitude = own.position_ned_m[2]
        track = RadarTrack("R1", 30000, np.array([1., 0., 0.]),
                           np.array([30000., 0., altitude]), np.array([-250., 0., 0.]), 0., 0.)
        options = ("OFFSET_RIGHT_30", "OFFSET_LEFT_30")
        defaults = Doctrine().defaults
        for side in (-1, 1):
            extra = EnemyAircraftState(
                "R2", own.position_ned_m + np.array([20000., side * 6000., 0.]),
                np.array([-250., 0., 0.]), "awacs", 0.)
            fighter.observation = SimpleNamespace(
                own=own, sef=(extra,), sff=(), sfm=(), sem=(), rwr_lock_alert=False)
            self.assertEqual(len(choose_turn(options, fighter, track, defaults)[1]), 2)

        doctrine = Doctrine()
        doctrine.rules = [{
            "id": "test", "state": "ANY", "next_state": "ATTACK",
            "action": {"choose_one": ["OFFSET_RIGHT_30", "OFFSET_LEFT_30"]},
        }]
        actions, headings = [], []
        for side in (-1, 1):
            fighter = self.fighter("B1", "Blue")
            fighter.launcher.next_launch_time = 1000.
            own = aircraft_kinematics(fighter.identifier, fighter.state)
            track = RadarTrack("R1", 30000., np.array([1., 0., 0.]),
                               own.position_ned_m + np.array([30000., 0., 0.]),
                               np.array([-250., 0., 0.]), 0., 0.)
            extra = EnemyAircraftState(
                "R2", own.position_ned_m + np.array([20000., side * 6000., 0.]),
                np.array([-250., 0., 0.]), "awacs", 0.)
            fighter.observation = SimpleNamespace(
                own=own, sef=(extra,), sff=(), sfm=(), sem=(), rwr_lock_alert=False)
            decision = FighterDecision(doctrine, "ATTACK").update(fighter, [track], [], 0.)
            apply_actions(fighter, decision.actions, [decision.track], self.trim, doctrine.defaults)
            actions.append(decision.actions)
            headings.append(fighter.heading_command_rad)
        self.assertNotEqual(*actions)
        self.assertLess(headings[0] * headings[1], 0.)

    def test_all_sem_warnings_affect_turn_selection(self):
        fighter = self.fighter("B1", "Blue")
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        options = ("MISSILE_BREAK_RIGHT", "MISSILE_BREAK_LEFT")
        choices = []
        for side in (-1, 1):
            fighter.observation = SimpleNamespace(
                own=own, sef=(), sff=(), sfm=(),
                sem=(MissileWarning("M1", 1000., 0., 0.),
                     MissileWarning("M2", 1500., side * math.pi / 2, 0.)),
            )
            fighter.mws.alerts = []
            choices.append(choose_turn(options, fighter, None, Doctrine().defaults)[0])
        self.assertNotEqual(*choices)

    def test_postures_use_tracked_target_and_all_defensive_contacts(self):
        fighter = self.fighter("B1", "Blue")
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        altitude = own.position_ned_m[2]
        track = RadarTrack(
            "A", 30000., np.array([1., 0., 0.]),
            np.array([30000., 0., altitude]),
            np.array([250. * math.cos(math.radians(30)),
                      250. * math.sin(math.radians(30)), 0.]), 0., 0.)
        near_defender = EnemyAircraftState(
            "B", own.position_ned_m + np.array([1000., 0., 0.]),
            np.array([250. * math.cos(math.radians(145)),
                      250. * math.sin(math.radians(145)), 0.]), "fcr", 0.)
        most_defensive = EnemyAircraftState(
            "C", own.position_ned_m + np.array([20000., 0., 0.]),
            np.array([250. * math.cos(math.radians(178)),
                      250. * math.sin(math.radians(178)), 0.]), "awacs", 0.)
        fighter.observation = SimpleNamespace(
            own=own, sef=(near_defender, most_defensive), sff=(), sfm=(), sem=(),
            rwr_lock_alert=False)
        engine = FighterDecision(Doctrine(), "ATTACK")
        _, _, conditions = engine.observe(fighter, [track], [], 0.)
        self.assertIn("OFFENSIVE_POSTURE", conditions)
        self.assertIn("DEFENSIVE_POSTURE", conditions)
        self.assertNotIn("TAIL_CHASE", conditions)
        self.assertEqual(fighter.maneuver_target_id, "C")

    def test_posture_uses_assigned_target_not_guidance_target(self):
        fighter = self.fighter("B1", "Blue")
        fighter.assignment_enabled = True
        fighter.assigned_target_id = "R1"
        fighter.guidance_target_id = "R2"
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        position = own.position_ned_m + np.array([30000., 0., 0.])
        engine = FighterDecision(Doctrine(), "ATTACK")
        for velocity, offensive, tail_chase in (
                ([250., 0., 0.], True, False),
                ([math.cos(math.radians(89.9)), math.sin(math.radians(89.9)), 0.], True, False),
                ([0., 250., 0.], False, True),
                ([math.cos(math.radians(90.1)), math.sin(math.radians(90.1)), 0.], False, True),
                ([-250., 0., 0.], False, True),
                ([0., 0., 0.], False, False)):
            with self.subTest(velocity=velocity):
                assigned = EnemyAircraftState("R1", position, np.array(velocity), "awacs", 0.)
                guidance = RadarTrack("R2", 30000., np.array([1., 0., 0.]),
                                      position, np.array([250., 0., 0.]), 0., 0.)
                fighter.observation = SimpleNamespace(
                    own=own, sef=(assigned,), sff=(), sfm=(), sem=(), rwr_lock_alert=False)
                track, _, conditions = engine.observe(fighter, [guidance], [], 0.)
                self.assertEqual(track.target_id, "R2")
                self.assertEqual("OFFENSIVE_POSTURE" in conditions, offensive)
                self.assertEqual("TAIL_CHASE" in conditions, tail_chase)

        fighter.assigned_target_id = "unknown"
        _, _, conditions = engine.observe(fighter, [guidance], [], 0.)
        self.assertNotIn("OFFENSIVE_POSTURE", conditions)
        self.assertNotIn("TAIL_CHASE", conditions)

    def test_defensive_posture_uses_enemy_ata_or_rwr_not_mws(self):
        fighter = self.fighter("B1", "Blue")
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        engine = FighterDecision(Doctrine(), "ATTACK")
        position = own.position_ned_m + np.array([30000., 0., 0.])
        for angle, expected in ((0., True), (59.9, True), (60., False), (60.1, False),
                                (180., False)):
            with self.subTest(angle=angle):
                radians = math.radians(angle)
                velocity = 250 * np.array([-math.cos(radians), math.sin(radians), 0.])
                enemy = EnemyAircraftState("R1", position, velocity, "awacs", 0.)
                fighter.observation = SimpleNamespace(
                    own=own, sef=(enemy,), sff=(), sfm=(), sem=(), rwr_lock_alert=False)
                _, _, conditions = engine.observe(fighter, [], [], 0.)
                self.assertEqual("DEFENSIVE_POSTURE" in conditions, expected)
                self.assertEqual(fighter.maneuver_target_id, "R1" if expected else None)

        fighter.observation = SimpleNamespace(
            own=own, sef=(), sff=(), sfm=(),
            sem=(MissileWarning("M1", 1000., 0., 0.),), rwr_lock_alert=False)
        _, _, conditions = engine.observe(fighter, [], [], 0.)
        self.assertNotIn("DEFENSIVE_POSTURE", conditions)
        fighter.observation.rwr_lock_alert = True
        _, events, conditions = engine.observe(fighter, [], [], 1.)
        self.assertIn("RWR_LOCK_WARNING", events)
        self.assertIn("DEFENSIVE_POSTURE", conditions)
        self.assertIsNone(fighter.maneuver_target_id)
        fighter.observation.rwr_lock_alert = False
        track = RadarTrack("R1", 30000., np.array([1., 0., 0.]),
                           position, np.array([-250., 0., 0.]), 0., 0.)
        _, _, conditions = engine.observe(fighter, [track], [], 2.)
        self.assertIn("DEFENSIVE_POSTURE", conditions)
        self.assertEqual(fighter.maneuver_target_id, "R1")

    def test_offsets_and_180_turn_choose_direction_away_from_nearest_enemy(self):
        fighter = self.fighter("B1", "Blue")
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        altitude = own.position_ned_m[2]
        closest = EnemyAircraftState(
            "near", own.position_ned_m + np.array([5000., 1000., 0.]),
            np.array([-250., 0., 0.]), "fcr", 0.)
        maneuver_target = EnemyAircraftState(
            "maneuver", own.position_ned_m + np.array([20000., 0., 0.]),
            np.array([-250., 0., 0.]), "fcr", 0.)
        fighter.observation = SimpleNamespace(
            own=own, sef=(closest, maneuver_target), sff=(), sfm=(), sem=())
        fighter.maneuver_target_id = "maneuver"
        track = RadarTrack(
            "maneuver", 20000., np.array([1., 0., 0.]),
            maneuver_target.position_ned_m, maneuver_target.velocity_ned_mps, 0., 0.)
        for offset in (30, 45):
            with self.subTest(offset=offset):
                selected, _ = choose_turn(
                    (f"OFFSET_RIGHT_{offset}", f"OFFSET_LEFT_{offset}"),
                    fighter, track, Doctrine().defaults)
                self.assertEqual(selected, f"OFFSET_LEFT_{offset}")

        selected, _ = choose_turn(
            ("TURN_AGAINST_FIGHTER_RIGHT", "TURN_AGAINST_FIGHTER_LEFT"),
            fighter, track, Doctrine().defaults)
        self.assertEqual(selected, "TURN_AGAINST_FIGHTER_LEFT")
        target_heading = math.pi
        self.assertLess(turn_heading_error(target_heading, 0., selected), 0.)
        self.assertGreater(turn_heading_error(target_heading, 0.,
                                               "TURN_AGAINST_FIGHTER_RIGHT"), 0.)
        apply_actions(fighter, (selected,), (track,), self.trim, Doctrine().defaults)
        self.assertTrue(turn_in_progress(fighter))
        self.assertLess(fighter_controls(fighter, self.trim)[1], 0.)


if __name__ == "__main__":
    unittest.main()
