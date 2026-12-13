import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from main import export_fighter, export_missile, main
from tacview import TacviewExporter


class TacviewExportTests(unittest.TestCase):
    def test_main_removes_destroyed_fighter_once_in_casualty_frame(self):
        fighter = SimpleNamespace(
            state=np.array([300., 0., 0., 0., 0., 0., 0., 0., -9000., 1., 0., 0., 0.]),
            identifier="B_U2", side="Blue", role="F-16 UAV", color="Blue", alive=True,
            radar=SimpleNamespace(hard_lock_target_id=None))
        environment = SimpleNamespace(time_s=0., dt=.05, missiles=[], last_decisions=[])

        def step():
            environment.time_s += environment.dt
            if environment.time_s > .05:
                fighter.alive = False
            return []

        environment.step = step
        environment.finished = lambda: False
        environment.finish_at_time_limit = lambda: None
        environment.objective_result = "Blue"
        environment.objective_reason = "time_limit"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "hit.acmi"
            with patch("main.trim_f16", return_value={"success": True}), \
                    patch("main.build_scenario", return_value=[fighter]), \
                    patch("main.ScenarioEnvironment", return_value=environment):
                main(max_time_s=.15, output_path=output)
            lines = output.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(sum(line.startswith("100,") for line in lines), 1)
        self.assertEqual(lines.count("-100"), 1)
        self.assertLess(lines.index("#0.10"), lines.index("-100"))
        self.assertLess(lines.index("-100"), lines.index("#0.15"))

    def test_main_exports_lock_changes_and_clears_destroyed_target(self):
        fighters = [
            SimpleNamespace(
                state=np.array([300., 0., 0., 0., 0., 0., 0., 0., -9000., 1., 0., 0., 0.]),
                identifier=identifier, side=side, role="F-16 MAV", color=side, alive=True,
                radar=SimpleNamespace(hard_lock_target_id=None),
            )
            for identifier, side in (("B1", "Blue"), ("R1", "Red"), ("R2", "Red"))
        ]
        blue, red, other = fighters
        environment = SimpleNamespace(time_s=0., dt=.05, missiles=[], last_decisions=[])

        def step():
            environment.time_s += environment.dt
            frame = round(environment.time_s / environment.dt)
            if frame == 1:
                blue.radar.hard_lock_target_id = "R1"
                red.radar.hard_lock_target_id = "B1"
            elif frame == 2:
                blue.radar.hard_lock_target_id = "R2"
                red.radar.hard_lock_target_id = None
            elif frame == 3:
                other.alive = False
            elif frame == 4:
                blue.radar.hard_lock_target_id = "R1"
            elif frame == 5:
                blue.alive = False
            return []

        environment.step = step
        environment.finished = lambda: False
        environment.finish_at_time_limit = lambda: None
        environment.objective_result = "Blue"
        environment.objective_reason = "time_limit"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "locks.acmi"
            with patch("main.trim_f16", return_value={"success": True}), \
                    patch("main.build_scenario", return_value=fighters), \
                    patch("main.ScenarioEnvironment", return_value=environment):
                main(max_time_s=.25, output_path=output)
            lines = output.read_text(encoding="utf-8-sig").splitlines()

        self.assertLess(lines.index("101,LockedTarget=100,LockedTargetMode=1"), lines.index("#0.10"))
        first_lock = lines.index("100,LockedTarget=101,LockedTargetMode=1")
        self.assertLess(next(i for i, line in enumerate(lines) if line.startswith("101,T=")), first_lock)
        self.assertLess(first_lock, lines.index("#0.10"))
        self.assertLess(lines.index("#0.10"), lines.index("100,LockedTarget=102,LockedTargetMode=1"))
        self.assertLess(lines.index("101,LockedTarget=0,LockedTargetMode=0"), lines.index("#0.15"))
        self.assertLess(lines.index("#0.15"), lines.index("100,LockedTarget=0,LockedTargetMode=0"))
        self.assertLess(lines.index("100,LockedTarget=0,LockedTargetMode=0"), lines.index("-102"))
        self.assertLess(lines.index("#0.20"), lines.index("100,LockedTarget=101,LockedTargetMode=1", first_lock + 1))
        self.assertEqual(lines.count("-100"), 1)

    def test_main_removes_inactive_missile_from_subsequent_frames(self):
        missile = SimpleNamespace(
            position_ned_m=np.array([0., 0., -9000.]),
            velocity_ned_mps=np.array([500., 0., 0.]),
            identifier="R_M1-AIM120-1", launcher_id="R_M1",
            active=True, mode="terminal")
        environment = SimpleNamespace(
            time_s=0., dt=.05, missiles=[missile], last_decisions=[])

        def step():
            environment.time_s += environment.dt
            if environment.time_s > .05:
                missile.active = False
                missile.mode = "hit"
            return []

        environment.step = step
        environment.finished = lambda: False
        environment.finish_at_time_limit = lambda: None
        environment.objective_result = "Blue"
        environment.objective_reason = "time_limit"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "miss.acmi"
            with patch("main.trim_f16", return_value={"success": True}), \
                    patch("main.build_scenario", return_value=[]), \
                    patch("main.ScenarioEnvironment", return_value=environment):
                main(max_time_s=.15, output_path=output)
            lines = output.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(sum(line.startswith("300,") for line in lines), 1)
        self.assertEqual(lines.count("-300"), 1)
        self.assertLess(lines.index("#0.10"), lines.index("-300"))
        self.assertLess(lines.index("-300"), lines.index("#0.15"))

    def test_fighter_model_and_callsign(self):
        for side, role, identifier, model, callsign in (
                ("Blue", "MAV", "B_M", "F-16", "B-MAV"),
                ("Blue", "UAV", "B_U1", "B-2", "B-U1"),
                ("Blue", "UAV", "B_U2", "B-2", "B-U2"),
                ("Red", "MAV", "R_M", "MiG-29", "R-M"),
                ("Red", "MAV", "R_M1", "MiG-29", "R-M1"),
                ("Red", "MAV", "R_M2", "MiG-29", "R-M2"),
                ("Red", "MAV", "R_M3", "MiG-29", "R-M3")):
            with self.subTest(identifier=identifier):
                fighter = SimpleNamespace(
                    state=np.array([300., 0., 0., 0., 0., 0., 0., 0., -9000., 1., 0., 0., 0.]),
                    side=side,
                    role=f"F-16 {role}",
                    identifier=identifier,
                    color=side,
                )
                exporter = TacviewExporter()

                export_fighter(exporter, "100", fighter, 37., 127.)
                export_fighter(exporter, "100", fighter, 37., 127.)

                properties = exporter.lines[0].split(",")
                self.assertIn(f"Name={model}", properties)
                self.assertIn(f"CallSign={callsign}", properties)
                self.assertIn("Type=Air+FixedWing", properties)
                self.assertIn(f"Color={side}", properties)
                self.assertNotIn("Name=", exporter.lines[1])
                self.assertNotIn("CallSign=", exporter.lines[1])
                self.assertEqual(fighter.identifier, identifier)

    def test_missile_name_includes_launcher_and_sequence(self):
        missile = SimpleNamespace(
            position_ned_m=np.array([0., 0., -9000.]),
            velocity_ned_mps=np.array([500., 0., 0.]),
            identifier="R_M1-AIM120-2",
            launcher_id="R_M1",
        )
        exporter = TacviewExporter()

        export_missile(exporter, "300", missile, 37., 127.)

        self.assertIn("Name=R_M1_2", exporter.lines[0])
        self.assertNotIn("CallSign=", exporter.lines[0])


if __name__ == "__main__":
    unittest.main()
