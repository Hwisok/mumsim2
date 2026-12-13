import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from allocation import TeamAllocator
from combat import RadarTrack, aircraft_kinematics
from decision import Doctrine, FighterDecision
from environment import ScenarioEnvironment
from main import build_fighter
from trim import trim_f16


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16(alt_ft=30000, mach=0.9)

    def setUp(self):
        self.doctrine = Doctrine()
        self.allocator = TeamAllocator(self.doctrine)
        self.allocator.terminal_horizon = lambda missile, track, time_s: 10.0
        self.allocator.can_support = lambda fighter, track, horizon: True

    def fighter(self, identifier="B1", north=0, side="Blue", role="F-16 MAV"):
        return build_fighter(identifier, side, role, self.trim, north, 0,
                             0 if side == "Blue" else math.pi, side)

    def track(self, fighter, target="R1", north=30000):
        position = np.array([float(north), 0., fighter.state[8]])
        delta = position - fighter.state[6:9]
        distance = float(np.linalg.norm(delta))
        return RadarTrack(target, distance, delta / distance, position,
                          np.array([-250., 0, 0]), 0., 0.)

    def missile(self, identifier="M1", launcher="B1", target="R1"):
        return SimpleNamespace(identifier=identifier, launcher_id=launcher, target_id=target,
                               active=True, mode="midcourse", seeker_locked=False,
                               position_ned_m=np.array([0., 0., self.trim["state"][8]]))

    def test_real_rules_offsets_guidance_and_role_scope(self):
        cases = [("F-16 MAV", 52500, False, "R038", "OFFSET_RIGHT_30"),
                 ("F-16 MAV", 47500, True, "R039", "OFFSET_RIGHT_30"),
                 ("F-16 UAV", 52500, False, "R055", "OFFSET_RIGHT_30"),
                 ("F-16 UAV", 47500, False, "R056", "OFFSET_RIGHT_45")]
        for role, distance, guidance, expected, action in cases:
            with self.subTest(rule=expected):
                fighter = self.fighter(role=role)
                fighter.launcher.next_launch_time = 100
                fighter.rwr.lock_alert = True
                fighter.guidance_missile_ids = ("M1",) if guidance else ()
                engine = FighterDecision(self.doctrine)
                engine.state = "DEFENSIVE_ATTACK"
                result = engine.update(fighter, [self.track(fighter, north=distance)], [], 0)
                self.assertEqual(result.rule_id, expected)
                self.assertIn(expected, result.matched_rule_ids)
                self.assertEqual(result.actions, (action,))

    def test_actual_launch_precedes_matching_and_no_repeat_on_cooldown(self):
        fighter = self.fighter()
        fighter.rwr.lock_alert = True
        engine = FighterDecision(self.doctrine)
        engine.state = "DEFENSIVE_ATTACK"
        missiles = []
        result = engine.update(fighter, [self.track(fighter, north=47500)], missiles, 0)
        self.assertEqual(len(missiles), 1)
        self.assertIn("GUIDANCE_TASK_ASSIGNED", result.events)
        self.assertEqual(result.rule_id, "R039")
        self.assertEqual(result.execution_plan, ("LAUNCH", "OFFSET_RIGHT_30"))
        self.assertEqual(result.guidance_missile_ids, (missiles[0].identifier,))
        fighter.guidance_missile_ids = ()
        self.assertEqual(result.guidance_missile_ids, (missiles[0].identifier,))
        following = engine.update(fighter, [self.track(fighter, north=47500)], missiles, .5)
        self.assertNotIn("LAUNCH", following.actions)
        self.assertEqual(len(missiles), 1)

    def test_standalone_launch_rejects_second_missile_without_free_provider(self):
        self.doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine, initial_state="ATTACK")
        missiles = []
        track = self.track(fighter, north=10000)
        first = engine.update(fighter, [track], missiles, 0)
        second = engine.update(fighter, [track], missiles, 5)
        self.assertTrue(first.fired)
        self.assertFalse(second.fired)
        self.assertEqual(second.assessment.g_guidance, 0.0)
        self.assertEqual(fighter.guidance_missile_ids, (missiles[0].identifier,))
        self.assertEqual(len(missiles), 1)

    def test_standalone_launch_respects_guidance_cost_threshold(self):
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine, initial_state="ATTACK")
        missiles = []
        with patch("allocation.guidance_weight", return_value=3.0):
            result = engine.update(fighter, [self.track(fighter, north=10000)], missiles, 0)
        self.assertFalse(result.fired)
        self.assertEqual(result.assessment.g_guidance, 0.0)
        self.assertEqual(missiles, [])
        self.assertEqual(fighter.guidance_missile_ids, ())

    def test_failed_actual_launch_selects_no_launch_branch(self):
        fighter = self.fighter(role="F-16 UAV")
        self.doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        fighter.awacs_estimates["R2"] = (
            np.array([100000., 0., fighter.state[8]]), np.array([-250., 0., 0.]))
        track = replace(self.track(fighter, north=30000),
                        target_velocity_ned_mps=np.array([10., 0., 0.]))
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        with patch.object(fighter.launcher, "try_launch", return_value=None) as launch:
            result = engine.update(fighter, [track], [], 0)
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(result.rule_id, "R047")
        self.assertEqual(result.actions, ("TRACK",))
        self.assertIsNone(result.launched_missile_id)

    def test_last_round_assessment_target_survives_launch_callback_reallocation(self):
        fighter = self.fighter()
        fighter.assignment_enabled = True
        fighter.assigned_target_id = "R1"
        fighter.launcher.remaining = 1
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        missiles = []

        def on_launch(missile):
            missiles.append(missile)
            self.assertEqual(fighter.launcher.remaining, 0)
            fighter.assigned_target_id = None

        result = engine.update(fighter, [self.track(fighter, north=1000)], missiles, 0,
                               on_launch=on_launch)
        self.assertTrue(result.fired)
        self.assertEqual(result.assessment_target_id, "R1")
        self.assertIsNone(result.assigned_target_id)
        self.assertEqual(missiles[0].target_id, "R1")
        self.assertEqual(result.launched_missile_id, missiles[0].identifier)

    def test_previous_action_survives_no_match_and_actionless_transition(self):
        fighter = self.fighter()
        fighter.launcher.next_launch_time = 200
        engine = FighterDecision(self.doctrine)
        engine.state = "DEFENSIVE_ATTACK"
        fighter.rwr.lock_alert = True
        first = engine.update(fighter, [self.track(fighter, north=52500)], [], 0)
        fighter.rwr.lock_alert = False
        unmatched = engine.update(fighter, [self.track(fighter, north=52500)], [], 90)
        self.assertIn("LONG_RWR_WARNING", unmatched.events)
        self.assertEqual(unmatched.rule_id, "R014")
        self.assertNotEqual(first.actions, unmatched.actions)
        for state, rule in (("ATTACK", "R013"), ("DEFENSIVE_ATTACK", "R016")):
            engine.state = state
            fighter.launcher.remaining = 0
            result = engine.update(fighter, [self.track(fighter)], [], engine.next_update_s)
            self.assertEqual(result.rule_id, rule)
            self.assertEqual(result.state, "AUXILIARY")
            self.assertEqual(result.actions, unmatched.actions)
            self.assertEqual(result.previous_state, state)
        fighter.enemy_elimination_confirmed = True
        result = engine.update(fighter, [], [], engine.next_update_s)
        self.assertEqual(result.rule_id, "R007")
        self.assertEqual(result.actions, ("RTB",))

    def test_hungarian_global_assignment_and_capacity(self):
        first, second = self.fighter(), self.fighter("B2", north=40000)
        tracks = {f.identifier: [self.track(f, "R1", 30000), self.track(f, "R2", 80000)]
                  for f in (first, second)}
        self.allocator.targets([first, second], tracks, 0)
        self.assertEqual({first.assigned_target_id, second.assigned_target_id}, {"R1", "R2"})
        self.assertEqual(first.assigned_target_id, "R2")
        self.assertEqual(second.assigned_target_id, "R1")
        third = self.fighter("B3")
        tracks["B3"] = [self.track(third)]
        self.allocator.targets([first, second, third], tracks, 1)
        self.assertEqual(third.assigned_target_id, "R1")
        self.assertTrue(third.assignment_is_fallback)
        self.assertEqual(sum(not f.assignment_is_fallback for f in (first, second, third)), 2)
        result = FighterDecision(self.doctrine, initial_state="ATTACK").update(
            third, tracks["B3"], [], 0)
        self.assertEqual(result.track.target_id, "R1")
        self.assertIn("LAUNCH", result.actions)

    def test_hysteresis_rate_and_supplementary_adjustment(self):
        fighter = self.fighter()
        tracks = {"B1": [self.track(fighter, "R1", 30000), self.track(fighter, "R2", 60000)]}
        self.allocator.targets([fighter], tracks, 0)
        tracks["B1"] = [self.track(fighter, "R1", 70000), self.track(fighter, "R2", 10000)]
        self.allocator.targets([fighter], tracks, 1)
        self.assertEqual(fighter.assigned_target_id, "R1")
        self.allocator.targets([fighter], tracks, 11)
        self.assertEqual(fighter.assigned_target_id, "R2")
        tracks["B1"] = [self.track(fighter, "R1", 70000)]
        self.allocator.targets([fighter], tracks, 11.1)
        self.assertEqual(fighter.assigned_target_id, "R1")
        fighter.launcher.remaining = 0
        self.allocator.targets([fighter], tracks, 11.2)
        self.assertEqual(fighter.assigned_target_id, "R1")
        self.assertTrue(fighter.assignment_is_fallback)

    def test_awacs_assignment_and_disabled_nearest_fallback(self):
        fighter = self.fighter()
        fighter.awacs_estimates = {"R2": (np.array([80000., 0, fighter.state[8]]), np.zeros(3))}
        self.allocator.targets([fighter], {}, 0)
        self.assertEqual(fighter.assigned_target_id, "R2")
        self.doctrine.data["target_assignment"]["enabled"] = False
        self.allocator.targets([fighter], {}, 1)
        engine = FighterDecision(self.doctrine)
        result = engine.update(fighter, [self.track(fighter, "R1", 70000),
                                         self.track(fighter, "R2", 80000)], [], 0)
        self.assertEqual(result.track.target_id, "R1")

    def test_target_assignment_prefers_fcr_but_preserves_prior_target(self):
        for previous, expected in ((None, "R1"), ("R2", "R2")):
            with self.subTest(previous=previous):
                self.allocator = TeamAllocator(self.doctrine)
                fighter = self.fighter()
                fighter.decision = SimpleNamespace(state="ATTACK")
                fighter.awacs_estimates = {
                    "R2": (np.array([30000., 0, fighter.state[8]]), np.zeros(3)),
                }
                fighter.assigned_target_id = previous
                self.doctrine.data["target_assignment"]["hysteresis_s"] = 0
                self.allocator.changed_at["B1"] = -1
                tracks = {"B1": [self.track(fighter, "R1", 30000)]}
                self.allocator.targets([fighter], tracks, 1)
                self.assertEqual(fighter.assigned_target_id, expected)

    def test_awacs_phase_uses_allocated_target_but_fcr_event_is_sensor_wide(self):
        fighter = self.fighter()
        fighter.assignment_enabled = True
        fighter.assigned_target_id = "R2"
        fighter.awacs_estimates = {
            "R1": (np.array([10000., 0, fighter.state[8]]), np.zeros(3)),
            "R2": (np.array([150000., 0, fighter.state[8]]), np.zeros(3)),
        }
        engine = FighterDecision(self.doctrine)
        track, events, conditions = engine.observe(fighter, [self.track(fighter)], [], 0)
        self.assertEqual(track.target_id, "R2")
        self.assertIn("FCR_DETECTS_ENEMY", events)
        self.assertIn("BEYOND_PHASE_1", conditions)
        engine.state = "DEFENSIVE_ATTACK"
        fighter.awacs_estimates["R2"] = (np.array([52500., 0, fighter.state[8]]), np.zeros(3))
        _, _, conditions = engine.observe(fighter, [], [], .25)
        self.assertIn("PHASE_1_2", conditions)
        fighter.assigned_target_id = None
        _, _, conditions = engine.observe(fighter, [], [], .5)
        self.assertNotIn("BEYOND_PHASE_1", conditions)

    def test_equal_specificity_general_rules_follow_yaml_order(self):
        fighter = self.fighter()
        fighter.launcher.remaining = 0
        fighter.rwr.lock_alert = True
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        result = engine.update(fighter, [self.track(fighter)], [], 0)
        self.assertEqual(result.rule_id, "R012")

    def test_awacs_only_behind_target_executes_geometry_rules_without_firing(self):
        for role, rule_id in (("F-16 MAV", "R032"), ("F-16 UAV", "R046")):
            with self.subTest(role=role):
                fighter = self.fighter(role=role)
                fighter.assignment_enabled = True
                fighter.assigned_target_id = "R1"
                fighter.awacs_estimates = {
                    "R1": (np.array([-30000., 0, fighter.state[8]]), np.array([250., 0, 0])),
                    "R2": (np.array([1000., 0, fighter.state[8]]), np.array([-250., 0, 0])),
                }
                engine = FighterDecision(self.doctrine)
                engine.state = "ATTACK"
                missiles = []
                result = engine.update(fighter, [], missiles, 0)
                self.assertEqual(result.rule_id, rule_id)
                self.assertIn("PHASE_3_4", result.conditions)
                self.assertIn("DEFENSIVE_POSTURE", result.conditions)
                self.assertNotIn("OFFENSIVE_POSTURE", result.conditions)
                self.assertNotIn("FCR_DETECTS_ENEMY", result.events)
                self.assertEqual(result.track.target_id, "R1")
                self.assertEqual(result.actions[0], "TURN_AGAINST_FIGHTER_RIGHT")
                self.assertFalse(result.fired)
                self.assertFalse(result.assessment.is_authorized)
                self.assertEqual(fighter.launcher.remaining, 6)
                self.assertFalse(missiles)
                self.assertIsNone(engine.combat_track(fighter, []))

    def test_e5_requires_90_quiet_seconds_after_the_last_warning_and_rearms(self):
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine)
        for time, locked, expected in (
            (0., False, False),
            (100., False, False),  # No prior warning.
            (101., True, False),
            (190.5, False, False),
            (191., True, False),  # A new warning at the deadline takes precedence.
            (281., True, False),  # A warning that stays active is not quiet.
            (370.5, False, False),
            (371., False, True),
            (371., False, True),  # Re-evaluating the same decision sees the same event.
            (371.5, False, False),
            (372., True, False),
            (462., False, True),
        ):
            with self.subTest(time=time, locked=locked):
                fighter.rwr.lock_alert = locked
                _, events, _ = engine.observe(fighter, [], [], time)
                self.assertEqual("RWR_LOCK_WARNING" in events, locked)
                self.assertEqual("LONG_RWR_WARNING" in events, expected)

    def test_actual_yaml_decisions_without_e5_in_60km_pair(self):
        mav = self.fighter()
        uav = self.fighter("R1", north=60000, side="Red", role="F-16 UAV")
        mav.launcher.next_launch_time = 100
        uav.launcher.next_launch_time = 100
        env = ScenarioEnvironment([mav, uav], self.trim, dt=.05, doctrine=self.doctrine)
        seen = set()
        for _ in range(700):
            env.step()
            for _, _, result in env.last_decisions:
                self.assertNotIn("LONG_RWR_WARNING", result.events)
                seen.add(result.rule_id)
            for fighter in (mav, uav):
                self.assertTrue(np.isfinite(fighter.state).all())
                self.assertAlmostEqual(float(np.linalg.norm(fighter.state[9:13])), 1.)
        self.assertIn("R012", seen)
        self.assertIn("R042", seen)
        self.assertIn("R060", seen)

    def test_best_sensor_guidance_grouping_handover_and_terminal(self):
        self.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        first, second = self.fighter(), self.fighter("B2", north=20000)
        missiles = [self.missile(), self.missile("M2")]
        tracks = {f.identifier: [self.track(f)] for f in (first, second)}
        self.allocator.guidance([first, second], tracks, missiles)
        # Inside 50km with equal yaw/fuel/status, supplied factors tie;
        # target range is not an additional invented guidance factor.
        self.assertEqual(first.guidance_missile_ids, ("M1", "M2"))
        self.assertEqual(second.guidance_missile_ids, ())
        self.assertEqual(first.guidance_target_id, "R1")
        tracks["B1"] = []
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(second.guidance_missile_ids, ("M1", "M2"))
        self.doctrine.data["guidance_assignment"]["handover_enabled"] = False
        tracks["B1"] = [self.track(first)]
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(second.guidance_missile_ids, ("M1", "M2"))
        for missile in missiles:
            missile.mode = "terminal"
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertFalse(first.guidance_missile_ids or second.guidance_missile_ids)
        self.assertIsNone(first.guidance_target_id)
        self.assertIsNone(second.guidance_target_id)
        self.assertTrue(all(m.guidance_provider_id is None for m in missiles))

    def test_guidance_target_cannot_authorize_combat_shot(self):
        fighter = self.fighter()
        fighter.assignment_enabled = True
        fighter.guidance_missile_ids = ("M1",)
        missiles = [self.missile()]
        result = FighterDecision(self.doctrine).update(fighter, [self.track(fighter)], missiles, 0)
        self.assertEqual(result.track.target_id, "R1")
        self.assertIn("GUIDANCE_TASK_ASSIGNED", result.events)
        self.assertNotIn("LAUNCH", result.actions)

    def test_guidance_single_missile_capacity_and_required_launcher(self):
        first, second = self.fighter(), self.fighter("B2", north=20000)
        missiles = [self.missile(), self.missile("M2")]
        tracks = {f.identifier: [self.track(f)] for f in (first, second)}
        config = self.doctrine.data["guidance_assignment"]
        config["support_multiple_missiles"] = False
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(len(first.guidance_missile_ids), 1)
        self.assertEqual(len(second.guidance_missile_ids), 1)
        config["support_multiple_missiles"] = True
        config["launcher_must_guide"] = True
        missiles[1].launcher_id = "B2"
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(missiles[0].guidance_provider_id, "B1")
        self.assertEqual(missiles[1].guidance_provider_id, "B2")
        config["launcher_must_guide"] = False
        config["enabled"] = False
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(missiles[0].guidance_provider_id, "B1")
        self.assertEqual(missiles[1].guidance_provider_id, "B2")

    def test_multiple_guidance_targets_share_capable_provider_when_enabled(self):
        self.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        fighter = self.fighter()
        missiles = [self.missile(target="R1"), self.missile("M2", target="R2")]
        tracks = {"B1": [self.track(fighter, "R1", 50000), self.track(fighter, "R2", 30000)]}
        self.allocator.guidance([fighter], tracks, missiles)
        self.assertEqual(fighter.guidance_missile_ids, ("M1", "M2"))
        self.assertEqual(fighter.guidance_target_id, "R2")
        self.assertTrue(all(m.guidance_provider_id == "B1" for m in missiles))
        self.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = False
        self.allocator.guidance([fighter], tracks, missiles)
        self.assertEqual(len(fighter.guidance_missile_ids), 1)
        self.assertEqual(sum(m.guidance_provider_id == "B1" for m in missiles), 1)

    def test_no_handover_preserves_distinct_providers_for_same_target(self):
        self.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        first, second = self.fighter(), self.fighter("B2", north=20000)
        missiles = [self.missile(), self.missile("M2")]
        missiles[0].guidance_provider_id = "B1"
        missiles[1].guidance_provider_id = "B2"
        tracks = {f.identifier: [self.track(f)] for f in (first, second)}
        self.doctrine.data["guidance_assignment"]["handover_enabled"] = False
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(missiles[0].guidance_provider_id, "B1")
        self.assertEqual(missiles[1].guidance_provider_id, "B2")
        self.assertEqual(first.guidance_missile_ids, ("M1",))
        self.assertEqual(second.guidance_missile_ids, ("M2",))

    def test_no_handover_duplicate_reservations_suspend_overflow_deterministically(self):
        first, second = self.fighter(), self.fighter("B2", north=20000)
        missiles = [self.missile("M2"), self.missile("M1")]
        for missile in missiles:
            missile.guidance_provider_id = "B1"
        tracks = {f.identifier: [self.track(f)] for f in (first, second)}
        config = self.doctrine.data["guidance_assignment"]
        config["handover_enabled"] = False
        config["support_multiple_missiles"] = False
        for _ in range(2):
            self.allocator.guidance([first, second], tracks, missiles)
            self.assertEqual(missiles[0].guidance_provider_id, None)
            self.assertEqual(missiles[1].guidance_provider_id, "B1")
            self.assertEqual(first.guidance_missile_ids, ("M1",))
            self.assertEqual(second.guidance_missile_ids, ())
        missiles[1].active = False
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(missiles[0].guidance_provider_id, "B1")
        self.assertEqual(first.guidance_missile_ids, ("M2",))

    def test_value_launch_in_tactical_rule_fires_only_once(self):
        fighter = self.fighter(role="F-16 UAV")
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        missiles = []
        with patch.object(fighter.launcher, "try_launch", wraps=fighter.launcher.try_launch) as launch:
            result = engine.update(fighter, [self.track(fighter, north=30000)], missiles, 0)
        self.assertTrue(result.fired)
        self.assertEqual(len(missiles), 1)
        self.assertEqual(fighter.launcher.remaining, 5)
        self.assertEqual(sum(1 for a in result.execution_plan if a == "LAUNCH"), 1)
        self.assertLessEqual(launch.call_count, 2)

    def test_environment_datalink_uses_provider_not_launcher(self):
        first, second = self.fighter(), self.fighter("B2", north=20000)
        red = self.fighter("R1", north=50000, side="Red")
        env = ScenarioEnvironment([first, second, red], self.trim, doctrine=self.doctrine)
        target_track = self.track(first, north=50000)
        from combat import evaluate_launch_condition
        missile = first.launcher.try_launch(0, aircraft_kinematics("B1", first.state), target_track,
                                            evaluate_launch_condition(target_track, 4, 0, False))
        self.assertIsNotNone(missile)
        env.missiles.append(missile)
        # Only the non-launcher retains an FCR track for the handover.
        first.radar.detection_range_m = 1000
        with patch.object(missile, "step", wraps=missile.step) as step:
            env.step()
        self.assertEqual(missile.guidance_provider_id, "B2")
        datalink = step.call_args.args[3]
        self.assertIsNotNone(datalink)
        np.testing.assert_allclose(datalink.target_position_ned_m, env.kinematics["R1"].position_ned_m)

    def test_datalink_and_guidance_maneuver_use_missile_target_not_combat_assignment(self):
        first, second = self.fighter(), self.fighter("B2", north=20000)
        red1 = self.fighter("R1", north=50000, side="Red")
        red4 = self.fighter("R4", north=35000, side="Red")
        env = ScenarioEnvironment([first, second, red1, red4], self.trim, doctrine=self.doctrine)
        target_track = self.track(first, "R1", 50000)
        from combat import evaluate_launch_condition
        missile = first.launcher.try_launch(
            0, aircraft_kinematics("B1", first.state), target_track,
            evaluate_launch_condition(target_track, 4, 0, False))
        env.missiles.append(missile)
        first.radar.detection_range_m = 1000
        second.assigned_target_id = "R4"
        second.assignment_enabled = True
        with patch.object(env.allocator, "targets"), \
                patch.object(missile, "step", wraps=missile.step) as step:
            env.step()
        self.assertEqual(missile.guidance_provider_id, "B2")
        self.assertEqual(step.call_args.args[3].target_id, "R1")
        self.assertEqual(second.assigned_target_id, "R4")
        self.assertEqual(second.guidance_target_id, "R1")
        result = next(decision for _, identifier, decision in env.last_decisions if identifier == "B2")
        self.assertEqual(result.track.target_id, "R1")
        self.assertEqual(result.assessment_target_id, "R4")
        self.assertEqual(result.guidance_target_id, "R1")

    def test_environment_exposes_only_current_step_decisions(self):
        first = self.fighter()
        red = self.fighter("R1", north=50000, side="Red")
        env = ScenarioEnvironment([first, red], self.trim, doctrine=self.doctrine)
        self.assertEqual(env.last_decisions, [])
        env.step()
        self.assertEqual([identifier for _, identifier, _ in env.last_decisions], ["B1", "R1"])
        self.assertTrue(all(time == 0 for time, _, _ in env.last_decisions))
        self.assertIs(env.last_decisions[0][2], first.decision.last_decision)
        env.step()
        self.assertEqual(env.last_decisions, [])

    def test_trace_uses_immutable_allocation_snapshots_after_reassignment(self):
        import csv
        import io
        from main import DecisionTrace

        fighter = self.fighter()
        fighter.assignment_enabled = True
        fighter.assigned_target_id = "R1"
        missiles = []
        result = FighterDecision(self.doctrine, initial_state="ATTACK").update(
            fighter, [self.track(fighter)], missiles, 0)
        original_guidance = result.guidance_missile_ids
        self.assertTrue(original_guidance)
        fighter.assigned_target_id = "R2"
        fighter.guidance_missile_ids = ("ANOTHER-MISSILE",)
        stream = io.StringIO()
        DecisionTrace(stream).record(0., fighter, result)
        row = next(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(row["target"], "R1")
        self.assertEqual(row["assessment_target"], "R1")
        self.assertEqual(row["guidance_missiles"], ";".join(original_guidance))
        self.assertEqual(row["guidance_target"], "R1")
        self.assertEqual(row["launch_guidance_provider"], "B1")
        self.assertEqual(row["g_guidance"], "1.0")


if __name__ == "__main__":
    unittest.main()
