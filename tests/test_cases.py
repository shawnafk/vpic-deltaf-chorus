"""Input validation tests. No compiled backend, MPI or Python packages needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from cases import CASES, parameters
from run import environment, program


class CaseTests(unittest.TestCase):
    def test_decks(self):
        for name in CASES:
            with self.subTest(name=name):
                p = parameters(name)
                target = "vpic-chorus" if CASES[name].parent.name == "open" else "vpic-df"
                self.assertEqual(program(p), target)
        for suffix in ("", "2"):
            steady = parameters("steady"+suffix)
            self.assertEqual(parameters("mask"+suffix), dict(steady, MASK_HOT=1))
            self.assertEqual(parameters("match"+suffix), dict(steady, MASK_HOT=1, INCOMING=1))
            self.assertEqual(parameters("right"+suffix),
                             dict(steady, ENDS=1, RESERVE=0.35 if suffix else 0.10))

    def test_override_precedence(self):
        override = ROOT / "examples/configs/linear-short.json"
        self.assertEqual(parameters("linear", override)["STEPS"], 500)
        self.assertEqual(parameters("linear", override, 37)["STEPS"], 37)
        with self.assertRaises(ValueError):
            parameters("linear", override, 501)
        self.assertEqual(parameters("linear")["STEPS"], 15000)

    def test_bad_inputs(self):
        bad = {
            "smoke": ['[]', '{"bad":1}', '{"HOT":2,"HOT":3}', '{"STEPS":0}',
                      '{"DT":0.5}', '{"MODE":128}', '{"BAND":7}', '{"LAYER":1}',
                      '{"NH":NaN}', '{"INCOMING":0}', '{"FS":true}', '{"HOT":23.5}'],
            "open-smoke": ['{"DIR_K":0}', '{"PS":1}', '{"NH":0}', '{"ENDS":0}',
                           '{"INCOMING":2}', '{"RESERVE":0.00001}', '{"PROBE":0}',
                           '{"STEPS":30000000}', '{"MODE":1}', '{"DT":0.02}']
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "override.json"
            for name, samples in bad.items():
                for sample in samples:
                    with self.subTest(name=name, sample=sample):
                        path.write_text(sample)
                        with self.assertRaises(ValueError):
                            parameters(name, path)

    def test_no_shell_overrides(self):
        with patch.dict(os.environ, {"CURV":"4", "DIR_K":"1", "OMP_NUM_THREADS":"9"}):
            env = environment(parameters("linear"), 2)
        self.assertEqual(float(env["CURV"]), 0)
        self.assertNotIn("DIR_K", env)
        self.assertEqual(env["OMP_NUM_THREADS"], "2")

    def test_dry_run_creates_no_output_and_can_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output"
            cmd = [sys.executable, str(ROOT / "examples/run.py"), "--case", "open-smoke",
                   "--dry-run", "--steps", "12", "--out", str(out)]
            manifest = json.loads(subprocess.check_output(cmd, cwd=folder))
            self.assertFalse(out.exists())
            path = Path(folder) / "parameters.json"
            path.write_text(json.dumps(manifest["parameters"]))
            self.assertEqual(parameters("open-smoke", path), parameters("open-smoke", steps=12))


if __name__ == "__main__":
    unittest.main()
