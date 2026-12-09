import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from allocation import TeamAllocator
from combat import Amraam, KinematicState, RadarTrack, aircraft_kinematics, predict_terminal_time
from decision import Doctrine, FighterDecision
from main import build_fighter
from scoring import guidance_weight
from trim import trim_f16


class GuidanceScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16()

    def setUp(self):
        self.allocator = TeamAllocator(Doctrine())
        self.allocator.terminal_horizon = lambda missile, track, time_s: 10.0
        self.allocator.can_support = lambda fighter, track, horizon: True

    def fighter(self, identifier="B1", north=0, state="ATTACK"):
        fighter = build_fighter(identifier, "Blue", "F-16 MAV", self.trim,
                                north, 0, 0, "Blue")
        fighter.decision = SimpleNamespace(state=state)
        return fighter

    def missile(self, identifier="M1", target="R1", provider=None, north=0):
        return SimpleNamespace(
            identifier=identifier, target_id=target, launcher_id="B1",
            active=True, mode="midcourse", seeker_locked=False,
            guidance_provider_id=provider,
            position_ned_m=np.array([float(north), 0, self.trim["state"][8]]),
        )

    def track(self, target="R1", yaw=0):
        return RadarTrack(target, 30000., np.array([1., 0, 0]),
                          np.array([30000., 0, self.trim["state"][8]]),
                          np.zeros(3), 0., math.radians(yaw))

    def test_guidance_cost_receives_degrees_pounds_and_kilometres(self):
        fighter = self.fighter()
        fighter.fuel_remaining_s = fighter.fuel_capacity_s * 2000 / fighter.fuel_capacity_lb
        missile = self.missile(north=125000)
        with patch("allocation.guidance_weight", wraps=guidance_weight) as score:
            self.allocator.guidance([fighter], {"B1": [self.track(yaw=55)]}, [missile])
        args, kwargs = score.call_args
        np.testing.assert_allclose([args[0], args[1], args[2], args[5]], [30, 55, 2000, 125])
        self.assertEqual(args[3:5], ("ATTACK", True))
        self.assertFalse(kwargs["guiding"])

    def test_fuel_status_yaw_and_missile_distance_change_selection(self):
        cases = ("fuel", "status", "yaw", "distance")
        for component in cases:
            with self.subTest(component=component):
                first, second = self.fighter(), self.fighter("B2")
                track1, track2 = self.track(), self.track()
                if component == "fuel":
                    first.fuel_remaining_s = first.fuel_capacity_s * 1400 / first.fuel_capacity_lb
                elif component == "status":
                    second.decision.state = "AUXILIARY"
                elif component == "yaw":
                    track1 = self.track(yaw=60)
                else:
                    first.state[6] = -100000
                missile = self.missile()
                launcher = self.fighter("B3")
                missile.launcher_id = "B3"
                self.allocator.guidance(
                    [first, second, launcher], {"B1": [track1], "B2": [track2]}, [missile])
                self.assertEqual(missile.guidance_provider_id, "B2")

    def test_default_single_capacity_handover_and_terminal_release(self):
        first, second = self.fighter(), self.fighter("B2")
        missiles = [self.missile(), self.missile("M2"), self.missile("M3", "R2")]
        tracks = {f.identifier: [self.track("R1"), self.track("R2")]
                  for f in (first, second)}
        self.assertFalse(self.allocator.doctrine.data["guidance_assignment"]["support_multiple_missiles"])
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(sorted(len(f.guidance_missile_ids) for f in (first, second)), [1, 1])
        self.assertEqual(sum(m.guidance_provider_id is None for m in missiles), 1)
        first.alive = False
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual(first.guidance_missile_ids, ())
        self.assertEqual(len(second.guidance_missile_ids), 1)
        guided = next(m for m in missiles if m.guidance_provider_id == "B2")
        guided.mode = "terminal"
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertIsNone(guided.guidance_provider_id)
        self.assertEqual(len(second.guidance_missile_ids), 1)
        self.assertNotEqual(second.guidance_missile_ids[0], guided.identifier)

    def test_default_single_task_handover_when_provider_unavailable(self):
        first, second = self.fighter(), self.fighter("B2")
        missile = self.missile(provider="B1")
        tracks = {"B1": [], "B2": [self.track()]}
        self.allocator.guidance([first, second], tracks, [missile])
        self.assertEqual(missile.guidance_provider_id, "B2")
        self.assertEqual(second.guidance_missile_ids, ("M1",))

    def test_consistency_uses_all_prior_targets_before_clearing_tasks(self):
        self.allocator.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        fighter = self.fighter()
        missiles = [self.missile(provider="B1"),
                    self.missile("M2", "R2", provider="B1"),
                    self.missile("M3", "R3")]
        tracks = {"B1": [self.track(target) for target in ("R1", "R2", "R3")]}
        with patch("allocation.guidance_weight", wraps=guidance_weight) as score:
            self.allocator.guidance([fighter], tracks, missiles)
        self.assertEqual([call.kwargs["guiding"] for call in score.call_args_list], [True] * 3)
        self.assertEqual([call.kwargs["consistent"] for call in score.call_args_list], [True, True, False])
        self.assertEqual(fighter.guidance_missile_ids, ("M1", "M2", "M3"))

    def test_multiple_support_still_prefers_each_missiles_launcher(self):
        self.allocator.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        first, second = self.fighter(), self.fighter("B2")
        missiles = [self.missile(), self.missile("M2")]
        missiles[1].launcher_id = "B2"
        tracks = {fighter.identifier: [self.track()] for fighter in (first, second)}
        self.allocator.guidance([first, second], tracks, missiles)
        self.assertEqual([missile.guidance_provider_id for missile in missiles], ["B1", "B2"])

    def test_available_launcher_resumes_guidance_from_teammate(self):
        first, second = self.fighter(), self.fighter("B2")
        missile = self.missile(provider="B2")
        tracks = {f.identifier: [self.track()] for f in (first, second)}
        for _ in range(3):
            self.allocator.guidance([first, second], tracks, [missile])
            self.assertEqual(missile.guidance_provider_id, "B1")

    def test_unavailable_or_terminal_prior_task_does_not_trigger_guidance_status(self):
        fighter = self.fighter()
        old = self.missile(provider="B1")
        new = self.missile("M2", "R2")
        for terminal in (False, True):
            old.mode = "terminal" if terminal else "midcourse"
            old.guidance_provider_id = "B1"
            new.guidance_provider_id = None
            with patch("allocation.guidance_weight", wraps=guidance_weight) as score:
                self.allocator.guidance([fighter], {"B1": [self.track("R2")]}, [old, new])
            self.assertTrue(all(not call.kwargs["guiding"] for call in score.call_args_list))

    def test_awacs_picture_cannot_replace_fcr_for_guidance(self):
        fighter = self.fighter()
        fighter.awacs_estimates = {"R1": (np.array([30000., 0, fighter.state[8]]), np.zeros(3))}
        missile = self.missile()
        with patch("allocation.guidance_weight") as score:
            self.allocator.guidance([fighter], {"B1": []}, [missile])
        score.assert_not_called()
        self.assertIsNone(missile.guidance_provider_id)

    def test_group_cost_uses_farthest_missile_not_only_first(self):
        self.allocator.doctrine.data["guidance_assignment"]["support_multiple_missiles"] = True
        fighter = self.fighter()
        missiles = [self.missile(), self.missile("M2", north=350000)]
        with patch("allocation.guidance_weight", wraps=guidance_weight) as score:
            self.allocator.guidance([fighter], {"B1": [self.track()]}, missiles)
        self.assertEqual([call.args[5] for call in score.call_args_list], [0, 350])

    def test_threshold_inclusive_and_applies_when_ranking_disabled(self):
        for ranking in (True, False):
            for weight, accepted in ((2.5, True), (2.500001, False)):
                with self.subTest(ranking=ranking, weight=weight):
                    fighter = self.fighter()
                    missile = self.missile()
                    self.allocator.doctrine.data["guidance_assignment"]["best_sensor_priority"] = ranking
                    with patch("allocation.guidance_weight", return_value=weight):
                        self.allocator.guidance([fighter], {"B1": [self.track()]}, [missile])
                    self.assertEqual(missile.guidance_provider_id, "B1" if accepted else None)
                    self.assertEqual(bool(fighter.guidance_missile_ids), accepted)

    def test_existing_task_abandoned_even_without_handover(self):
        config = self.allocator.doctrine.data["guidance_assignment"]
        for handover in (True, False):
            with self.subTest(handover=handover):
                config["handover_enabled"] = handover
                fighter = self.fighter()
                missile = self.missile(provider="B1")
                with patch("allocation.guidance_weight", return_value=2.6):
                    self.allocator.guidance([fighter], {"B1": [self.track()]}, [missile])
                self.assertIsNone(missile.guidance_provider_id)
                self.assertEqual(fighter.guidance_missile_ids, ())
                self.assertIsNone(fighter.guidance_target_id)

    def test_task_hands_over_to_acceptable_candidate(self):
        first, second = self.fighter(), self.fighter("B2")
        first.fuel_remaining_s = first.fuel_capacity_s * 1000 / first.fuel_capacity_lb
        track1 = self.track(yaw=60)
        missile = self.missile(provider="B1")
        self.allocator.guidance([first, second], {"B1": [track1], "B2": [self.track()]}, [missile])
        self.assertEqual(missile.guidance_provider_id, "B2")
        self.assertEqual(first.guidance_missile_ids, ())

    def test_no_handover_reservation_can_resume_but_not_force_unsafe_task(self):
        config = self.allocator.doctrine.data["guidance_assignment"]
        config["handover_enabled"] = False
        fighter = self.fighter()
        missile = self.missile(provider="B1")
        tracks = {"B1": [self.track()]}
        for weight, expected in ((2., "B1"), (3., None), (2., "B1")):
            with patch("allocation.guidance_weight", return_value=weight):
                self.allocator.guidance([fighter], tracks, [missile])
            self.assertEqual(missile.guidance_provider_id, expected)
            self.assertEqual(missile.guidance_reserved_provider_id, "B1")

    def test_launcher_only_and_disabled_allocation_still_allow_abandonment(self):
        config = self.allocator.doctrine.data["guidance_assignment"]
        for enabled, launcher_only in ((False, False), (True, True)):
            config["enabled"] = enabled
            config["launcher_must_guide"] = launcher_only
            fighter = self.fighter()
            missile = self.missile(provider="B1")
            with patch("allocation.guidance_weight", return_value=3.):
                self.allocator.guidance([fighter], {"B1": [self.track()]}, [missile])
            self.assertIsNone(missile.guidance_provider_id)

    def test_target_range_factor_changes_provider(self):
        from dataclasses import replace
        first, second = self.fighter(), self.fighter("B2")
        missile = self.missile()
        launcher = self.fighter("B3")
        missile.launcher_id = "B3"
        tracks = {"B1": [self.track()], "B2": [replace(self.track(), range_m=60000)]}
        self.allocator.guidance([first, second, launcher], tracks, [missile])
        self.assertEqual(missile.guidance_provider_id, "B2")


class GuidanceFeasibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trim = trim_f16()

    def setUp(self):
        self.doctrine = Doctrine()
        self.allocator = TeamAllocator(self.doctrine)
        self.launcher = build_fighter("B1", "Blue", "F-16 MAV", self.trim, 0, 0, 0, "Blue")
        self.teammate = build_fighter("B2", "Blue", "F-16 UAV", self.trim, -30000, 0, 0, "Blue")
        for fighter in (self.launcher, self.teammate):
            fighter.decision = FighterDecision(self.doctrine, "ATTACK")

    def shot(self, target_velocity=(-100., 0., 0.)):
        target = KinematicState(
            "R1", np.array([30000., 0., self.launcher.state[8]]),
            np.array(target_velocity), np.zeros(3))
        tracks = {}
        for fighter in (self.launcher, self.teammate):
            own = aircraft_kinematics(fighter.identifier, fighter.state)
            tracks[fighter.identifier] = fighter.radar.scan(own, [target])
        track = tracks["B1"][0]
        missile = Amraam(
            "M1", "B1", "R1", aircraft_kinematics("B1", self.launcher.state),
            target, 0., high_lob=True)
        return missile, track, tracks

    def test_forecast_does_not_mutate_missile_and_requires_seeker_acquisition(self):
        missile, track, _ = self.shot()
        position, velocity, mass = missile.position_ned_m.copy(), missile.velocity_ned_mps.copy(), missile.mass_kg
        horizon = predict_terminal_time(missile, track, 0.)
        self.assertGreater(horizon, 0.)
        self.assertLess(horizon, missile.lifetime_s)
        np.testing.assert_array_equal(missile.position_ned_m, position)
        np.testing.assert_array_equal(missile.velocity_ned_mps, velocity)
        self.assertEqual(missile.mass_kg, mass)
        self.assertFalse(missile.seeker_acquired)
        missile.seeker_acquired = True
        self.assertGreater(predict_terminal_time(missile, track, 0.), 1.)
        from dataclasses import replace
        nearby = replace(track, target_position_ned_m=position + np.array([10000., 0., 0.]))
        self.assertIsNone(predict_terminal_time(missile, nearby, missile.lifetime_s))
        missile, track, _ = self.shot((-100., 1200., 0.))
        self.assertIsNone(predict_terminal_time(missile, track, 0.))

    def test_launcher_preferred_then_teammate_when_launcher_cannot_retain_track(self):
        missile, track, tracks = self.shot()
        fighters = [self.launcher, self.teammate]
        self.assertEqual(self.allocator.launch_provider(
            self.launcher, track, fighters, tracks, [], 0.), "B1")
        missile, track, tracks = self.shot((-100., 800., 0.))
        horizon = predict_terminal_time(missile, track, 0.)
        self.assertFalse(self.allocator.can_support(self.launcher, track, horizon))
        self.assertTrue(self.allocator.can_support(self.teammate, tracks["B2"][0], horizon))
        self.assertEqual(self.allocator.launch_provider(
            self.launcher, track, fighters, tracks, [], 0.), "B2")
        self.allocator.guidance(fighters, tracks, [missile], 0.)
        self.assertEqual(missile.guidance_provider_id, "B2")
        self.teammate.radar.detection_range_m = 1000.
        self.allocator.guidance(fighters, {"B1": tracks["B1"], "B2": []}, [missile], .05)
        self.assertIsNone(missile.guidance_provider_id)
        _, _, recovered_tracks = self.shot()
        self.allocator.guidance(fighters, {"B1": recovered_tracks["B1"], "B2": []}, [missile], .1)
        self.assertEqual(missile.guidance_provider_id, "B1")

    def test_busy_or_bingo_teammate_cannot_enable_launch(self):
        _, track, tracks = self.shot((-100., 800., 0.))
        fighters = [self.launcher, self.teammate]
        busy = SimpleNamespace(active=True, mode="midcourse", seeker_locked=False,
                               guidance_provider_id="B2", target_id="R2")
        self.assertIsNone(self.allocator.launch_provider(
            self.launcher, track, fighters, tracks, [busy], 0.))
        self.teammate.fuel_remaining_lb = self.doctrine.data["simulation"]["fuel_bingo_lb"]
        self.assertIsNone(self.allocator.launch_provider(
            self.launcher, track, fighters, tracks, [], 0.))

    def test_tactical_launch_commits_eligible_teammate_to_the_missile_target(self):
        _, track, tracks = self.shot((-100., 800., 0.))
        fighters = [self.launcher, self.teammate]
        self.doctrine.data["launch_decision"]["side_policies"]["Blue"]["tactical_launch_exception"] = True
        self.doctrine.rules = [{
            "id": "TEST", "state": "ANY", "next_state": "ATTACK",
            "decision": {"choose_one": ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"]},
            "action": ["TRACK"],
        }]
        missiles = []

        def on_launch(missile):
            missiles.append(missile)
            self.allocator.guidance(fighters, tracks, missiles, 0.)

        with patch("decision.predict_intercept", return_value=False):
            result = self.launcher.decision.update(
                self.launcher, tracks["B1"], missiles, 0., on_launch=on_launch,
                guidance_provider=lambda launcher, target: self.allocator.launch_provider(
                    launcher, target, fighters, tracks, missiles, 0.))
        self.assertTrue(result.fired)
        self.assertEqual(result.assessment.g_guidance, 1.)
        self.assertEqual(missiles[0].guidance_provider_id, "B2")
        self.assertEqual(self.teammate.guidance_target_id, "R1")

    def test_terminal_forecast_cache_invalidates_for_target_maneuver(self):
        from dataclasses import replace
        missile, track, _ = self.shot()
        with patch("allocation.predict_terminal_time", side_effect=[20., 25.]) as predict:
            self.assertEqual(self.allocator.terminal_horizon(missile, track, 0.), 20.)
            advanced = replace(
                track, target_position_ned_m=track.target_position_ned_m + 0.1 * track.target_velocity_ned_mps)
            self.assertAlmostEqual(self.allocator.terminal_horizon(missile, advanced, .1), 19.9)
            changed = replace(advanced, target_velocity_ned_mps=advanced.target_velocity_ned_mps + [0., 2., 0.])
            self.assertEqual(self.allocator.terminal_horizon(missile, changed, .1), 25.)
            self.assertEqual(predict.call_count, 2)

    def test_future_radar_clutter_and_range_are_checked(self):
        _, track, _ = self.shot()
        self.assertTrue(self.allocator.can_support(self.launcher, track, 10.))
        self.launcher.radar.detection_range_m = 20000.
        self.assertFalse(self.allocator.can_support(self.launcher, track, 10.))
        self.launcher.radar.detection_range_m = 100000.
        from dataclasses import replace
        look_down = replace(
            track, target_position_ned_m=track.target_position_ned_m + np.array([0., 0., 1000.]),
            target_velocity_ned_mps=aircraft_kinematics("B1", self.launcher.state).velocity_ned_mps)
        self.assertFalse(self.allocator.can_support(self.launcher, look_down, 10.))

    def test_infeasible_guidance_has_infinite_weight(self):
        self.assertEqual(guidance_weight(
            30., 0., 7000., "ATTACK", True, 0., guidance_available=False), math.inf)

    def test_value_and_tactical_launch_reject_missing_provider(self):
        _, track, _ = self.shot()
        self.doctrine.data["launch_decision"]["side_policies"]["Blue"]["tactical_launch_exception"] = True
        self.doctrine.rules = [{
            "id": "TEST", "state": "ANY", "next_state": "ATTACK",
            "decision": {"choose_one": ["TACTICAL_LAUNCH", "NO_TACTICAL_LAUNCH"]},
            "action": ["TRACK"],
        }]
        missiles = []
        with patch("decision.predict_intercept", return_value=True):
            result = self.launcher.decision.update(
                self.launcher, [track], missiles, 0., guidance_provider=lambda *_: None)
        self.assertFalse(result.fired)
        self.assertFalse(result.assessment.is_authorized)
        self.assertEqual(result.assessment.g_guidance, 0.)
        self.assertEqual(result.assessment.d_value_m, 0.)
        self.assertEqual(self.launcher.launcher.remaining, 6)
        self.assertEqual(missiles, [])


if __name__ == "__main__":
    unittest.main()
