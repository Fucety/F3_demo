"""Локальные проверки автономной демонстрации F3."""
from __future__ import annotations

import ast
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo_f3  # noqa: E402


class F3DemoTests(unittest.TestCase):
    def test_core_is_engine_independent(self) -> None:
        forbidden = {"ctypes", "unreal", "unity", "godot", "torch", "cv2", "run", "trace"}
        for name in ("regulator.py", "baselines.py", "geometry.py"):
            tree = ast.parse((ROOT / "core" / name).read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertFalse(imported & forbidden, f"{name} импортирует запрещённый модуль: {imported & forbidden}")

    def test_sample_sequence_contract_and_adaptation(self) -> None:
        cfg = json.loads((ROOT / "core" / "f3_params.json").read_text(encoding="utf-8"))
        seq = demo_f3.load_sequence(ROOT / "data" / "ceiling01_s0_f0_f23.npz")
        outputs, per_frame = demo_f3.run_f3_sequence(seq, cfg)

        self.assertEqual(outputs["C"].shape, (24, 72, 128))
        self.assertEqual(per_frame[0]["valid_pixels"], 0)
        self.assertEqual(per_frame[0]["H_max_all"], 1.0)

        last = per_frame[-1]
        self.assertEqual(last["frame"], 23)
        self.assertEqual(last["valid_pixels"], 9144)
        self.assertEqual(last["reset_pixels"], 72)
        self.assertGreater(last["history_used_fraction"], 0.99)
        self.assertGreater(last["H_cap_valid_max"] - last["H_cap_valid_min"], 10.0)
        self.assertGreater(last["tau_valid_max"] - last["tau_valid_min"], 1.0)
        self.assertGreater(last["eta_pos_pixels"], 0)

        # Проверяем, что результат с историей отличается от простого сброса (raw).
        self.assertFalse(np.array_equal(outputs["C"][-1, :, :-1], outputs["raw"][-1, :, :-1]))
        # Правый столбец (valid=False) всегда сбрасывается.
        np.testing.assert_array_equal(outputs["C"][-1, :, -1], outputs["raw"][-1, :, -1])
        np.testing.assert_array_equal(outputs["H"][-1, :, -1], 1.0)

    def test_cli_repeatability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out1 = pathlib.Path(tmp) / "r1"
            out2 = pathlib.Path(tmp) / "r2"
            rc1 = demo_f3.main(["--out", str(out1), "--no-plots"])
            rc2 = demo_f3.main(["--out", str(out2), "--no-plots"])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            s1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
            s2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s1, s2)
            with np.load(out1 / "f3_outputs.npz") as a1, np.load(out2 / "f3_outputs.npz") as a2:
                self.assertEqual(a1.files, a2.files)
                for key in a1.files:
                    np.testing.assert_array_equal(a1[key], a2[key])

    def test_rejects_non_1d_profile_flow(self) -> None:
        flow = np.zeros((4, 4, 2), dtype=np.float32)
        flow[0, 0, 0] = 1.0
        flow[1, 0, 1] = 1.0
        sid = np.ones((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            demo_f3.build_geometry(flow, sid, sid, first=False)


if __name__ == "__main__":
    unittest.main()
