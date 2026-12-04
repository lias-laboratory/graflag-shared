"""stream_suffix.py's probe on a fixture share, as on the manager.

    cd graflag-shared/benchmark && python3 -m unittest test_stream_suffix -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_suffix  # noqa: E402


class Probe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.shared = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.y = (rng.random(400) < 0.2).astype(int)
        self.s = rng.random(400) + self.y * 0.3
        self.s[5] = float("nan")
        self.s[10:20] = 0.5                       # a block of ties

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, scores, labels):
        d = self.shared / "experiments" / name
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps(
            {"scores": [None if np.isnan(v) else float(v) for v in scores],
             "ground_truth": [int(v) for v in labels]}).replace("null", "NaN"))

    def probe(self, plan):
        done = subprocess.run([sys.executable, "-c", stream_suffix.PROBE, str(self.shared), json.dumps(plan)],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_suffix_auc_matches_sklearn_with_ties_and_nan(self):
        from sklearn.metrics import roc_auc_score
        n = 300
        self.write("ffade", self.s[-n:], self.y[-n:])
        self.write("midas", self.s, self.y)
        out = self.probe({"d": {"reference": ["ffade"], "others": {"MIDAS": ["midas"]}}})["d"]
        row = out["runs"]["MIDAS"]["midas"]
        keep = np.isfinite(self.s)
        self.assertAlmostEqual(row["auc_all"], roc_auc_score(self.y[keep], self.s[keep]), places=12)
        tail_s, tail_y = self.s[-n:], self.y[-n:]
        self.assertAlmostEqual(row["auc_suffix"], roc_auc_score(tail_y, tail_s), places=12)
        self.assertEqual(out["suffix_edges"], n)

    def test_a_run_whose_labels_do_not_line_up_gets_no_number(self):
        n = 300
        self.write("ffade", self.s[-n:], self.y[-n:])
        shifted = np.roll(self.y, 1)
        self.write("other", self.s, shifted)
        row = self.probe({"d": {"reference": ["ffade"], "others": {"X": ["other"]}}})["d"]["runs"]["X"]["other"]
        self.assertTrue(row["misaligned"])
        self.assertNotIn("auc_suffix", row)


class Plan(unittest.TestCase):
    def test_graph_stream_variants_and_unscored_seeds_are_left_out(self):
        cell = lambda exps, bad=(): {"auc_roc": {"mean": 0.9}, "experiments": exps,   # noqa: E731
                                     "not_scored": {s: {} for s in bad}}
        tables = {"static": {
            "F-FADE|anograph_darpa": cell({"0": "f0", "1": "f1"}),
            "F-FADE|anograph_iscx": cell({"0": "g0"}),
            "MIDAS|anograph_darpa": cell({"0": "m0", "1": "m1"}, bad=("1",)),
            "AnoGraph|anograph_darpa": cell({"0": "a0"}),
            "DOMINANT|bond_books": cell({"0": "d0"})}}
        plan = stream_suffix.plan_from(tables)
        self.assertEqual(plan["anograph_darpa"]["reference"], ["f0", "f1"])
        self.assertEqual(plan["anograph_darpa"]["others"], {"MIDAS": ["m0"]})


if __name__ == "__main__":
    unittest.main()
