import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from combat import Amraam, LaunchAssessment, RadarTrack, aircraft_kinematics, evaluate_launch_condition
from control import INSTANTANEOUS_ACTIONS, apply_actions, fighter_controls
from decision import Doctrine, FighterDecision, action_list, matches
from environment import ScenarioEnvironment, ScenarioFighter
from f16_tables import F16Tables
from main import build_fighter
from trim import trim_f16
from unittest.mock import patch


class DoctrineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doctrine = Doctrine()
        cls.trim = trim_f16(alt_ft=30000, mach=0.9)

    def fighter(self, name="B1", side="Blue", role="F-16 MAV", north=0, heading=0):
        return build_fighter(name, side, role, self.trim, north, 0, heading, side)

    def track(self, distance=30000, velocity=(-250, 0, 0)):
        return RadarTrack("R1", distance, np.array([1., 0, 0]),
                          np.array([distance, 0., self.trim["state"][8]]),
                          np.array(velocity, dtype=float), 0., 0.)

    def test_safe_yaml_and_generic_predicates(self):
        self.assertGreaterEqual(len(self.doctrine.rules), 65)
        expr = {"all": [{"event": "E"}, {"not_event": "F"},
                        {"any": [{"condition": "C"}, {"not_condition": "D"}]}]}
        self.assertTrue(matches(expr, {"E"}, {"C"}))
        self.assertFalse(matches(expr, {"E", "F"}, {"C"}))
        self.assertEqual(action_list({"choose_one": ["TRACK", "CIRCLE"]}), ["TRACK"])
        self.assertEqual(action_list({"action": ["TRACK"]}), ["TRACK"])

    def test_general_rules_precede_special_rules_then_specificity_and_order(self):
        doctrine = Doctrine()
        doctrine.rules = [
            {"id": "A", "state": "ANY", "next_state": "ATTACK", "action": ["TRACK"]},
            {"id": "B", "state": ["CRUISE"], "next_state": "ATTACK",
             "when": {"event": "E"}, "action": ["CLIMB"]},
            {"id": "C", "state": "CRUISE", "next_state": "ATTACK",
             "when": {"event": "E"}, "action": ["DESCEND"]},
        ]
        self.assertEqual(doctrine.select_rule("CRUISE", "MAV", {"E"}, set())["id"], "B")
        doctrine.rules.append({"id": "D", "state": "ANY", "next_state": "EVADE"})
        doctrine.rules.insert(0, {
            "id": "S", "role": "MAV", "state": "ANY", "next_state": "EVADE",
            "when": {"all": [{"event": "E"}, {"condition": "C"}]},
        })
        self.assertEqual(
            [r["id"] for r in doctrine.matching_rules("CRUISE", "MAV", {"E"}, {"C"})],
            ["B", "C", "A", "D", "S"])
        self.assertEqual(doctrine.select_rule("CRUISE", "MAV", {"E"}, {"C"})["id"], "B")

    def test_removed_doctrine_extensions_are_absent(self):
        self.assertNotIn("rule_arbitration", self.doctrine.data)
        self.assertNotIn("execution", self.doctrine.data)
        self.assertFalse({"c14", "c15", "c16", "c17", "c18", "c19", "c20"} &
                         {item["code"] for item in self.doctrine.data["conditions"].values()})
        self.assertFalse({"a18", "a19"} &
                         {item["code"] for item in self.doctrine.data["actions"].values()})
        self.assertFalse({f"R{i:03d}" for i in range(71, 79)} &
                         {rule["id"] for rule in self.doctrine.rules})

    def test_general_specificity_applies_even_with_safety_event(self):
        rules = self.doctrine.matching_rules(
            "ATTACK", "MAV", {"ALTITUDE_TOO_HIGH", "ENEMY_MISSILE_TERMINAL"},
            {"MISSILE_ASPECT_LT_145"})
        self.assertEqual([rule["id"] for rule in rules[:2]], ["R005", "R001"])

    def test_requested_rule_predicates_and_actions(self):
        rules = {rule["id"]: rule for rule in self.doctrine.rules}
        self.assertNotIn("R008A", rules)
        for rule_id in ("R023", "R025", "R026", "R030"):
            self.assertNotIn(rule_id, rules)
        self.assertEqual(rules["R014"]["when"]["all"], [
            {"event": "LONG_RWR_WARNING"}, {"not_event": "ALL_ENEMIES_DESTROYED"}])
        self.assertEqual(rules["R015"]["next_state"], "DEFENSIVE_ATTACK")
        self.assertNotIn("R019", rules)
        self.assertNotIn("action", rules["R020"])
        self.assertEqual(rules["R021"]["when"]["all"], [
            {"event": "ENEMY_MISSILE_TERMINAL"}, {"not_event": "EVADE_FAILURE"}])
        self.assertEqual(rules["R027"]["when"]["all"], [
            {"not_event": "ENEMY_MISSILE_TERMINAL"},
            {"event": "SAFETY_ASSESSMENT_COMPLETE"}])
        self.assertNotIn("action", rules["R027"])
        self.assertNotIn("decision", rules["R028"])
        self.assertEqual(
            rules["R032"]["when"]["all"],
            [{"condition": "DEFENSIVE_POSTURE"}, {"condition": "TAIL_CHASE"},
             {"condition": "PHASE_3_4"}],
        )
        self.assertEqual(rules["R035"]["action"]["choose_one"],
                         ["OFFSET_RIGHT_45", "OFFSET_LEFT_45"])

    def test_auxiliary_guidance_rules_and_mav_distance_rule(self):
        doctrine = self.doctrine
        for role in ("MAV", "UAV"):
            for defensive, expected, action in (
                    (False, "R017", ["TRACK"]),
                    (True, "R018", ["TURN_AGAINST_FIGHTER"])):
                for auxiliary in (False, True):
                    with self.subTest(role=role, defensive=defensive, auxiliary=auxiliary):
                        conditions = {"PHASE_3_4"}
                        if defensive:
                            conditions.add("DEFENSIVE_POSTURE")
                        if auxiliary:
                            conditions.add("AUXILIARY_CONDITION")
                        rule = doctrine.select_rule(
                            "AUXILIARY", role, {"GUIDANCE_TASK_ASSIGNED"}, conditions)
                        self.assertEqual((rule["id"], rule["action"], rule["next_state"]),
                                         (expected, action, "AUXILIARY"))
        for phase in ("PHASE_3_4", "MINIMUM_DISTANCE"):
            with self.subTest(phase=phase):
                rule = doctrine.select_rule("AUXILIARY", "MAV", set(), {phase})
                self.assertEqual((rule["id"], rule["action"], rule["next_state"]),
                                 ("R045", ["TURN_AGAINST_FIGHTER"], "AUXILIARY"))
        self.assertIsNone(doctrine.select_rule("AUXILIARY", "MAV", set(), set()))

    def test_actual_role_scope_and_launch_branch(self):
        conditions = {"OFFENSIVE_POSTURE", "DEFENSIVE_POSTURE", "PHASE_3_4", "MISSILES_AVAILABLE"}
        mav = self.doctrine.select_rule("ATTACK", "F-16 MAV", set(), conditions)
        uav = self.doctrine.select_rule("ATTACK", "F-16 UAV", set(), conditions)
        self.assertEqual(mav["id"], "R033")
        self.assertEqual(uav["id"], "R047")
        doctrine = Doctrine()
        doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        fighter = self.fighter(role="F-16 UAV")
        fighter.awacs_estimates["R2"] = (
            np.array([100000., 0., fighter.state[8]]), np.array([-250., 0., 0.]))
        track = self.track(30000, velocity=(10, 0, 0))
        engine = FighterDecision(doctrine)
        engine.state = "ATTACK"
        with patch("decision.evaluate_launch_condition", side_effect=[
                LaunchAssessment(1, 1, 0, 0, False),
                LaunchAssessment(1, 1, 1, 100000, True)]):
            result = engine.update(fighter, [track], [], 0)
        self.assertEqual(result.rule_id, "R047")
        self.assertIn("TACTICAL_LAUNCH", result.actions)
        self.assertIn("OFFSET_RIGHT_30", result.actions)
        engine.next_update_s = 0
        with patch("decision.evaluate_launch_condition", return_value=LaunchAssessment(1, 1, 0, 0, False)):
            result = engine.update(fighter, [track], [], .5)
        self.assertNotIn("LAUNCH", result.actions)
        self.assertEqual(result.actions, ("TRACK",))

    def test_two_hz_per_fighter_state_and_awacs_approach(self):
        fighter = self.fighter()
        fighter.awacs_estimates["R1"] = (np.array([150000., 0, -9000]), np.zeros(3))
        engine = FighterDecision(self.doctrine)
        self.assertEqual(engine.update(fighter, [], [], 0).actions, ("TRACK",))
        self.assertIsNone(engine.update(fighter, [], [], .49))
        self.assertIsNotNone(engine.update(fighter, [], [], .5))
        other = FighterDecision(self.doctrine)
        self.assertEqual(other.state, "CRUISE")

    def test_cruise_tracks_awacs_or_fcr_cue(self):
        blue = self.fighter(north=-70000)
        red = self.fighter("R1", "Red", north=70000, heading=math.pi)
        env = ScenarioEnvironment([blue, red], self.trim, doctrine=self.doctrine)
        self.assertTrue(all(not tracks for tracks in env.tracks.values()))
        self.assertIn("R1", blue.awacs_estimates)
        self.assertIn("B1", red.awacs_estimates)
        initial_distance = float(np.linalg.norm(red.state[6:9] - blue.state[6:9]))
        env.step()
        self.assertEqual(blue.decision.last_decision.rule_id, "R009")
        self.assertEqual(blue.decision.last_decision.state, "ATTACK")
        self.assertEqual(red.decision.last_decision.rule_id, "R009")
        self.assertEqual(red.decision.state, "ATTACK")
        self.assertLess(float(np.linalg.norm(red.state[6:9] - blue.state[6:9])), initial_distance)
        self.assertEqual(self.doctrine.select_rule(
            "CRUISE", "MAV", {"AWACS_DETECTS_ENEMY", "FCR_DETECTS_ENEMY"}, set()
        )["id"], "R009")
        self.assertEqual(self.doctrine.select_rule(
            "CRUISE", "MAV", {"FCR_DETECTS_ENEMY"}, set()
        )["id"], "R009")
        self.assertEqual(self.doctrine.select_rule("CRUISE", "MAV", set(), set())["id"], "R008")



    def test_mws_post_threat_timer_and_safety(self):
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine)
        fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([-1., 0, 0])}]
        engine.observe(fighter, [], [], 12)
        fighter.mws.alerts = []
        _, events, conditions = engine.observe(fighter, [], [], 13)
        self.assertIn("SAFETY_TIME_ACTIVE", conditions)
        self.assertNotIn("SAFETY_ASSESSMENT_COMPLETE", events)
        _, events, conditions = engine.observe(fighter, [], [], 21.9)
        self.assertIn("SAFETY_TIME_ACTIVE", conditions)
        self.assertNotIn("SAFETY_ASSESSMENT_COMPLETE", events)
        _, events, _ = engine.observe(fighter, [], [], 22)
        self.assertIn("SAFETY_ASSESSMENT_COMPLETE", events)
        _, events, _ = engine.observe(fighter, [], [], 22.5)
        self.assertNotIn("SAFETY_ASSESSMENT_COMPLETE", events)
        fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([-1., 0, 0])}]
        engine.observe(fighter, [], [], 23)
        fighter.mws.alerts = []
        _, events, _ = engine.observe(fighter, [], [], 33)
        self.assertIn("SAFETY_ASSESSMENT_COMPLETE", events)

    def test_every_action_is_bounded_and_offsets_do_not_accumulate(self):
        fighter = self.fighter()
        actions = list(self.doctrine.data["actions"])
        for action in actions:
            with self.subTest(action=action):
                apply_actions(fighter, [action], [self.track()], self.trim, self.doctrine.defaults)
                first = (fighter.heading_command_rad, fighter.altitude_command_m, fighter.speed_command_mps)
                apply_actions(fighter, [action], [self.track()], self.trim, self.doctrine.defaults)
                self.assertEqual(first, (fighter.heading_command_rad, fighter.altitude_command_m, fighter.speed_command_mps))
                controls = fighter_controls(fighter, self.trim)
                self.assertTrue(np.isfinite(controls).all())
                self.assertLessEqual(abs(controls[0]), math.radians(25))
                self.assertLessEqual(abs(controls[1]), math.radians(25))
                self.assertLessEqual(abs(controls[2]), math.radians(20))
                self.assertTrue(0 <= controls[3] <= 1)

    def test_no_launch_with_no_fuel(self):
        fighter = self.fighter()
        fighter.fuel_remaining_s = 0
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        with patch("decision.evaluate_launch_condition", return_value=LaunchAssessment(1, 1, 1, 100000, True)):
            result = engine.update(fighter, [self.track(10000)], [], 0)
        self.assertNotIn("LAUNCH", result.actions)
        self.assertEqual(fighter_controls(fighter, self.trim)[3], 0)

    def test_terminal_warning_overrides_attack(self):
        fighter = self.fighter()
        fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([-1., 0, 0])}]
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        result = engine.update(fighter, [self.track(10000)], [], 0)
        self.assertEqual(result.state, "EVADE")
        self.assertIn("MISSILE_BREAK_RIGHT", result.actions)
        self.assertIn("LAUNCH", result.actions)
        self.assertEqual(fighter.launcher.remaining, 5)

    def test_missed_missile_cannot_trigger_terminal_or_evade_failure(self):
        fighter = self.fighter()
        own = aircraft_kinematics(fighter.identifier, fighter.state)
        launcher = replace(own, identifier="R1",
                           position_ned_m=own.position_ned_m - np.array([1000., 0., 0.]),
                           forward_ned=np.array([1., 0., 0.]))
        missile = Amraam("incoming", "R1", fighter.identifier, launcher, own,
                         0., high_lob=False)
        missile.step(.05, .05, own, None)
        fighter.mws.update(fighter.identifier, [missile])
        engine = FighterDecision(self.doctrine)
        _, events, _ = engine.observe(fighter, [], [missile], 0.)
        self.assertIn("ENEMY_MISSILE_TERMINAL", events)
        missile.velocity_ned_mps *= -1
        missile.step(.05, .1, own, None)
        fighter.mws.update(fighter.identifier, [missile])
        result = engine.update(fighter, [], [missile], 18.)
        self.assertEqual(missile.mode, "miss")
        self.assertNotIn("ENEMY_MISSILE_TERMINAL", result.events)
        self.assertNotIn("EVADE_FAILURE", result.events)
        self.assertNotIn("TURN_AGAINST_MISSILE", result.actions)
        self.assertIsNone(engine.terminal_since_s)

    def test_turn_against_missile_turns_away_and_descends(self):
        fighter = self.fighter()
        # MWS direction is missile -> ownship; this missile is due east.
        fighter.mws.alerts = [{"range_m": 1000, "direction_ned": np.array([0., -1, 0])}]
        apply_actions(fighter, ["TURN_AGAINST_MISSILE"], [], self.trim, self.doctrine.defaults)
        self.assertAlmostEqual(fighter.heading_command_rad, -math.pi / 2)
        self.assertEqual(fighter.altitude_command_m,
                         fighter.control_anchor[1] - self.doctrine.defaults["altitude_step_m"])
        self.assertNotIn("TURN_AGAINST_MISSILE", INSTANTANEOUS_ACTIONS)

    def test_turn_against_fighter_turns_away_and_descends(self):
        fighter = self.fighter()
        apply_actions(fighter, ["TURN_AGAINST_FIGHTER"], [self.track(10000)],
                      self.trim, self.doctrine.defaults)
        self.assertAlmostEqual(abs(fighter.heading_command_rad), math.pi)
        self.assertEqual(fighter.altitude_command_m,
                         fighter.control_anchor[1] - self.doctrine.defaults["altitude_step_m"])
        self.assertNotIn("TURN_AGAINST_FIGHTER", INSTANTANEOUS_ACTIONS)
        self.assertLessEqual(fighter_controls(fighter, self.trim)[3],
                             F16Tables.mil_throttle)

    def test_evade_failure_can_transition_to_defense(self):
        for distance in (1000, 10000):
            with self.subTest(distance=distance):
                fighter = self.fighter()
                fighter.mws.alerts = [{"range_m": distance, "direction_ned": np.array([-1., 0, 0])}]
                engine = FighterDecision(self.doctrine)
                engine.state = "EVADE"
                first = engine.update(fighter, [self.track(distance)], [], 0)
                self.assertEqual(first.state, "EVADE")
                failed = engine.update(
                    fighter, [self.track(distance)], [], self.doctrine.defaults["evade_failure_duration_s"],
                )
                self.assertIn("EVADE_FAILURE", failed.events)
                self.assertEqual(failed.rule_id, "R024")
                self.assertEqual(failed.state, "DEFENSE")
                self.assertEqual(tuple(a for a in failed.actions if a != "LAUNCH"), ("TURN_AGAINST_MISSILE",))

    def test_persistent_missile_threat_activates_rule_25_after_safety_interval(self):
        fighter = self.fighter()
        fighter.mws.alerts = [{"range_m": 10000, "direction_ned": np.array([-1., 0, 0])}]
        engine = FighterDecision(self.doctrine, initial_state="EVADE")
        engine.update(fighter, [self.track(10000)], [], 0)
        result = engine.update(
            fighter, [self.track(10000)], [],
            self.doctrine.defaults["post_threat_safety_s"],
        )
        self.assertIn("SAFETY_TIME_ACTIVE", result.conditions)
        self.assertEqual(result.rule_id, "R021")
        self.assertEqual(result.state, "EVADE")

    def test_red_launch_policy_restricts_launch_to_attack_states(self):
        fighter = self.fighter("R_M1", "Red", role="F-16 MAV", north=0, heading=math.pi)
        engine = FighterDecision(self.doctrine)
        assessment = LaunchAssessment(1, 1, 1, 100000, True)
        with patch("decision.evaluate_launch_condition", return_value=assessment), \
                patch("decision.predict_intercept", return_value=True):
            held = engine.update(fighter, [self.track(45000)], [], 0)
            self.assertNotIn("LAUNCH", held.actions)
            engine.state = "ATTACK"
            engine.next_update_s = 0
            track = replace(self.track(30000, velocity=(250, 0, 0)),
                            line_of_sight_ned=np.array([-1., 0, 0]),
                            target_position_ned_m=np.array([-30000., 0, self.trim["state"][8]]))
            launched = engine.update(fighter, [track], [], .5)
        self.assertIn("LAUNCH", launched.actions)
        self.assertIn("TURN_AGAINST_FIGHTER_RIGHT", launched.actions)

    def test_optional_exception_only_in_tactical_branch_and_not_saturated(self):
        doctrine = Doctrine()
        doctrine.defaults["tactical_launch_exception"] = True
        doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
        fighter = self.fighter(role="F-16 UAV")
        fighter.awacs_estimates["R2"] = (
            np.array([100000., 0., fighter.state[8]]), np.array([-250., 0., 0.]))
        engine = FighterDecision(doctrine)
        engine.state = "ATTACK"
        with patch("decision.evaluate_launch_condition", wraps=evaluate_launch_condition) as scorer:
            missiles = [SimpleNamespace(active=True, launcher_id="B2", target_id="R1") for _ in range(2)]
            result = engine.update(fighter, [self.track(45000, velocity=(10, 0, 0))], missiles, 0)
            self.assertIn("TACTICAL_LAUNCH", result.actions)
            self.assertTrue(scorer.call_args.kwargs["tactical"])
            missiles = [SimpleNamespace(active=True, launcher_id="B2", target_id="R1") for _ in range(3)]
            result = engine.update(fighter, [self.track(45000, velocity=(10, 0, 0))], missiles, .5)
            self.assertFalse(result.fired)
            engine.state = "ATTACK"
            result = engine.update(fighter, [self.track(60000)], missiles, 1)
            self.assertFalse(result.fired)
            self.assertFalse(scorer.call_args.kwargs["tactical"])

    def test_phase_boundary_conditions_are_mutually_exclusive(self):
        phases = {"BEYOND_PHASE_1", "PHASE_1_2", "PHASE_2_3", "PHASE_3_4", "MINIMUM_DISTANCE"}
        for role, minimum in (("F-16 MAV", 25000), ("F-16 UAV", 20000)):
            for state in ("ATTACK", "AUXILIARY", "DEFENSIVE_ATTACK"):
                boundaries = [(45000, "PHASE_3_4"), (minimum, "PHASE_3_4"),
                              (minimum - 1, "MINIMUM_DISTANCE")]
                if state == "DEFENSIVE_ATTACK":
                    boundaries += [(55001, "BEYOND_PHASE_1"), (55000, "PHASE_1_2"),
                                   (50001, "PHASE_1_2"), (50000, "PHASE_2_3"),
                                   (45001, "PHASE_2_3")]
                else:
                    boundaries += [(45001, "BEYOND_PHASE_1")]
                for distance, expected in boundaries:
                    with self.subTest(role=role, state=state, distance=distance):
                        engine = FighterDecision(self.doctrine)
                        engine.state = state
                        _, _, conditions = engine.observe(self.fighter(role=role), [self.track(distance)], [], 0)
                        self.assertEqual(conditions & phases, {expected})

    def test_sensor_loss_is_not_confirmed_elimination(self):
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine)
        engine.observe(fighter, [self.track()], [], 0)
        _, events, _ = engine.observe(fighter, [], [], .5)
        self.assertNotIn("ALL_ENEMIES_DESTROYED", events)
        fighter.enemy_elimination_confirmed = True
        _, events, _ = engine.observe(fighter, [], [], 1)
        self.assertIn("ALL_ENEMIES_DESTROYED", events)

    def test_cooldown_selects_no_launch_branch(self):
        fighter = self.fighter(role="F-16 UAV")
        fighter.launcher.remaining = 1
        fighter.launcher.next_launch_time = 5
        fighter.awacs_estimates["R2"] = (
            np.array([100000., 0., fighter.state[8]]), np.array([-250., 0., 0.]))
        track = self.track(30000, velocity=(10, 0, 0))
        doctrine = Doctrine()
        doctrine.data["launch_decision"]["side_policies"]["Blue"][
            "tactical_launch_exception"] = True
        doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
        engine = FighterDecision(doctrine)
        engine.state = "ATTACK"
        missiles = [SimpleNamespace(active=True, launcher_id="B2", target_id="R1",
                                   launcher_side="Blue") for _ in range(2)]
        result = engine.update(fighter, [track], missiles, 0)
        self.assertEqual(result.rule_id, "R047")
        self.assertEqual(result.actions, ("TRACK",))
        result = engine.update(fighter, [track], missiles, 5)
        self.assertIn("TACTICAL_LAUNCH", result.actions)
        self.assertIn("OFFSET_RIGHT_30", result.actions)

    def test_value_distance_launch_does_not_take_tactical_branch_or_fire_twice(self):
        fighter = self.fighter(role="F-16 UAV")
        engine = FighterDecision(self.doctrine)
        engine.state = "ATTACK"
        missiles = []
        with patch("decision.evaluate_launch_condition", wraps=evaluate_launch_condition) as scorer:
            result = engine.update(fighter, [self.track(velocity=(10, 0, 0))], missiles, 0)
        self.assertEqual(result.actions, ("LAUNCH", "TRACK"))
        self.assertEqual(scorer.call_count, 1)
        self.assertFalse(scorer.call_args.kwargs["tactical"])
        self.assertEqual(len(missiles), 1)
        self.assertEqual(fighter.launcher.remaining, 5)

    def test_all_requested_rules_choose_tactical_launch_separately_from_maneuver(self):
        maneuvers = {
            "R033": (["TURN_AGAINST_FIGHTER"],) * 2,
            "R034": (["OFFSET_RIGHT_30", "OFFSET_LEFT_30"], ["TURN_AGAINST_FIGHTER"]),
            "R035": (["OFFSET_RIGHT_45", "OFFSET_LEFT_45"],) * 2,
            "R036": (["TURN_AGAINST_FIGHTER"],) * 2,
            "R041": (["TURN_AGAINST_FIGHTER"],) * 2,
            "R043": (["EMERGENCY_RIGHT_OFFSET_DESCEND", "EMERGENCY_LEFT_OFFSET_DESCEND"],) * 2,
            "R047": (["OFFSET_RIGHT_30", "OFFSET_LEFT_30"], ["TRACK"]),
            "R049": (["OFFSET_RIGHT_30", "OFFSET_LEFT_30"], ["TRACK"]),
            "R051": (["OFFSET_RIGHT_45", "OFFSET_LEFT_45"], ["TRACK"]),
            "R053": (["OFFSET_RIGHT_45", "OFFSET_LEFT_45"], ["TRACK"]),
            "R058": (["TURN_AGAINST_FIGHTER"],) * 2,
            "R059": (["OFFSET_RIGHT_45", "OFFSET_LEFT_45"],) * 2,
            "R062": (["TRACK"],) * 2,
            "R063": (["OFFSET_RIGHT_45", "OFFSET_LEFT_45"],) * 2,
        }
        self.assertEqual(self.doctrine.data["actions"]["TACTICAL_LAUNCH"]["code"], "a0")
        self.assertNotIn("LAUNCH", self.doctrine.data["actions"])
        self.assertEqual(
            {r["id"] for r in self.doctrine.rules if "decision" in r},
            set(maneuvers),
        )
        for rule in self.doctrine.rules:
            if rule["id"] not in maneuvers:
                continue
            self.assertEqual(rule["decision"]["choose_one"],
                             ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"])
            for authorized in (True, False):
                for left in (True, False):
                    with self.subTest(rule=rule["id"], authorized=authorized, left=left):
                        doctrine = Doctrine()
                        doctrine.rules = [rule]
                        doctrine.data["launch_decision"]["side_policies"]["Blue"][
                            "allowed_states"] = None
                        doctrine.data["launch_decision"]["side_policies"]["Blue"][
                            "tactical_launch_exception"] = True
                        doctrine.data["launch_decision"]["side_policies"]["Red"][
                            "tactical_launch_exception"] = True
                        role = rule.get(
                            "role", "UAV" if rule["id"] >= "R046" else "MAV")
                        fighter = self.fighter(
                            side=rule.get("side", "Blue"), role=f"F-16 {role}")
                        engine = FighterDecision(doctrine)
                        engine.state = rule["state"]
                        def leaves(expression):
                            if "all" in expression or "any" in expression:
                                for key in ("all", "any"):
                                    for child in expression.get(key, ()):
                                        yield from leaves(child)
                            else:
                                yield expression
                        predicates = list(leaves(rule["when"]))
                        events = {p["event"] for p in predicates if "event" in p}
                        conditions = {p["condition"] for p in predicates if "condition" in p}
                        def choose(options, *args):
                            self.assertNotIn("TACTICAL_LAUNCH", options)
                            return options[-1 if left else 0], ()
                        with patch.object(engine, "observe", return_value=(self.track(), events, conditions)), \
                                patch("decision.choose_turn", side_effect=choose), \
                                patch("decision.evaluate_launch_condition", side_effect=[
                                    LaunchAssessment(1, 1, 0, 0, False),
                                    LaunchAssessment(1, 1, 0, 0, authorized)]) as score:
                            result = engine.update(fighter, [self.track()], [], 0)
                        options = maneuvers[rule["id"]][0 if authorized else 1]
                        movement = options[-1 if left else 0]
                        expected = ("TACTICAL_LAUNCH", movement) if authorized else (movement,)
                        self.assertEqual(result.actions, expected)
                        self.assertEqual(result.fired, authorized)
                        self.assertEqual(result.rule_id, rule["id"])
                        self.assertEqual(result.state, rule["next_state"])
                        self.assertEqual(score.call_count, 2)
                        self.assertTrue(score.call_args.kwargs["tactical"])

    def test_tactical_launch_preserves_selected_no_guidance_rule(self):
        for distance, expected in ((30000, "R059"), (15000, "R063")):
            with self.subTest(rule=expected):
                doctrine = Doctrine()
                doctrine.data["launch_decision"]["side_policies"]["Blue"][
                    "allowed_states"] = None
                doctrine.data["launch_decision"]["side_policies"]["Blue"][
                    "tactical_launch_exception"] = True
                doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
                fighter = self.fighter(role="F-16 UAV")
                fighter.launcher.remaining = 1
                engine = FighterDecision(doctrine)
                engine.state = "DEFENSIVE_ATTACK"
                missiles = [SimpleNamespace(active=True, launcher_id="B2", target_id="R1",
                                           launcher_side="Blue") for _ in range(2)]
                result = engine.update(fighter, [self.track(distance, velocity=(10, 50, 0))], missiles, 0)
                self.assertEqual(result.rule_id, expected)
                self.assertEqual(result.actions, ("TACTICAL_LAUNCH", "OFFSET_RIGHT_45"))
                self.assertEqual(len(missiles), 3)
                self.assertEqual(fighter.launcher.remaining, 0)
                self.assertEqual(result.guidance_missile_ids, (missiles[-1].identifier,))

    def test_tactical_launch_keeps_physical_and_engagement_gates(self):
        for blocked in ("none", "no_track", "pitch", "yaw", "range", "empty",
                        "cooldown", "fuel", "duplicate", "saturated"):
            with self.subTest(blocked=blocked):
                doctrine = Doctrine()
                doctrine.data["launch_decision"]["side_policies"]["Blue"][
                    "allowed_states"] = None
                doctrine.data["launch_decision"]["side_policies"]["Blue"][
                    "tactical_launch_exception"] = True
                doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = (
                    blocked in ("duplicate", "saturated"))
                doctrine.rules = [{
                    "id": "TEST", "state": "ANY", "next_state": "ATTACK",
                    "decision": {"choose_one": ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"]},
                    "action": ["TRACK"],
                }]
                fighter = self.fighter()
                fighter.launcher.remaining = 0 if blocked == "empty" else 1
                fighter.launcher.next_launch_time = 5 if blocked == "cooldown" else 0
                if blocked == "fuel":
                    fighter.fuel_remaining_s = 0
                track = self.track(80001 if blocked == "range" else 45000)
                if blocked == "pitch":
                    track = replace(track, pitch_error_rad=math.radians(31))
                if blocked == "yaw":
                    track = replace(track, yaw_error_rad=math.radians(61))
                fighter.awacs_estimates["R1"] = (track.target_position_ned_m, track.target_velocity_ned_mps)
                missiles = [SimpleNamespace(active=True, launcher_id="B2", target_id="R1",
                                           launcher_side="Blue")
                            for _ in range(3 if blocked == "saturated" else 2)]
                with patch("decision.predict_intercept",
                           return_value=blocked in ("none", "saturated")):
                    result = FighterDecision(doctrine).update(
                        fighter, [] if blocked == "no_track" else [track], missiles, 0)
                can_fire = blocked in ("none", "saturated")
                self.assertEqual(result.fired, can_fire)
                self.assertTrue(
                    any(action in ("LAUNCH", "TACTICAL_LAUNCH")
                        for action in result.actions) == can_fire)
                if blocked == "saturated":
                    self.assertTrue(result.intercept_predicted)


    def test_red_launch_is_blocked_when_target_is_receding(self):
        doctrine = Doctrine()
        doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
        fighter = self.fighter("R_M2", "Red", north=0, heading=math.pi)
        track = replace(
            self.track(30000, velocity=(-500, 0, 0)),
            line_of_sight_ned=np.array([-1., 0, 0]),
            target_position_ned_m=np.array([-30000., 0., self.trim["state"][8]]))
        assessment = LaunchAssessment(1, 1, 1, 50000, True)
        with patch("decision.evaluate_launch_condition", return_value=assessment) as scorer:
            result = FighterDecision(doctrine, initial_state="ATTACK").update(
                fighter, [track], [], 0)
        self.assertFalse(result.fired)
        self.assertEqual(scorer.call_count, 1)

    def test_interceptable_salvo_bypasses_tracking_saturation(self):
        fighter = self.fighter()
        engine = FighterDecision(self.doctrine, initial_state="ATTACK")
        track = self.track(45000)
        missiles = [
            SimpleNamespace(active=True, launcher_id=f"B{index}", target_id="R1",
                            launcher_side="Blue")
            for index in range(2, 5)
        ]
        assessment = LaunchAssessment(0, 0, 0, 0, False)
        with patch("decision.evaluate_launch_condition", return_value=assessment), \
                patch("decision.predict_intercept", return_value=True):
            result = engine.update(
                fighter, [track], missiles, 0.,
                guidance_provider=lambda *_: fighter.identifier)
        self.assertTrue(result.fired)
        self.assertTrue(result.intercept_predicted)
        self.assertEqual(fighter.launcher.remaining, 5)



    def test_tactical_payload_labels_do_not_reset_control_anchor(self):
        fighter = self.fighter()
        apply_actions(fighter, ["TRACK"], [self.track()], self.trim, self.doctrine.defaults)
        anchor = fighter.control_anchor
        fighter.state[8] -= 500
        for label in ("TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"):
            apply_actions(fighter, [label, "TRACK"], [self.track()], self.trim, self.doctrine.defaults)
            self.assertEqual(fighter.control_actions, ("TRACK",))
            self.assertEqual(fighter.control_anchor, anchor)

    def test_environment_dead_target_cleanup_and_fresh_warnings(self):
        blue, red = self.fighter(), self.fighter("R1", "Red", north=30000, heading=math.pi)
        doctrine = Doctrine()
        doctrine.data["simulation"]["awacs_detection_range_m"] = {
            "Blue": 100000, "Red": 100000,
        }
        env = ScenarioEnvironment([blue, red], self.trim, doctrine=doctrine)
        self.assertTrue(blue.rwr.lock_alert)
        self.assertIn("R1", blue.awacs_estimates)
        missile = SimpleNamespace(active=True, target_id="R1", seeker_locked=True,
                                  identifier="M1", target_range_m=1000,
                                  target_line_of_sight_ned=np.array([1., 0, 0]))
        env.missiles.append(missile)
        red.alive = False
        env.refresh_sensors()
        self.assertFalse(missile.active)
        self.assertEqual(missile.mode, "target_lost")
        self.assertFalse(blue.rwr.lock_alert)
        self.assertIsNone(blue.rwr.locking_emitter_id)
        self.assertFalse(red.mws.alerts)
        self.assertFalse(blue.awacs_estimates)
        self.assertTrue(blue.enemy_elimination_confirmed)

    def test_sequential_launches_see_updated_saturation(self):
        blue1, blue2 = self.fighter(), self.fighter("B2")
        blue1.initial_state = blue2.initial_state = "ATTACK"
        red = self.fighter("R1", "Red", north=30000, heading=math.pi)
        doctrine = Doctrine()
        doctrine.data["target_assignment"]["constraints"]["max_shooters_per_target"] = 2
        doctrine.data["launch_decision"]["prohibit_duplicate_engagement"] = False
        env = ScenarioEnvironment([blue1, blue2, red], self.trim, doctrine=doctrine)
        seen_counts = []
        def assessment(track, remaining, count, threat, *, tactical=False):
            seen_counts.append(count)
            return LaunchAssessment(1, 1, 1, 100000, True)
        with patch("decision.evaluate_launch_condition", side_effect=assessment):
            env.step()
        self.assertEqual(seen_counts[:2], [0, 1])
        self.assertAlmostEqual(env.time_s, .05)
        self.assertTrue(all(np.isfinite(f.state).all() for f in env.fighters))


if __name__ == "__main__":
    unittest.main()
