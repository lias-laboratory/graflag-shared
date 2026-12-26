"""methods/dynwalk on the snapshot track: fitted on training, scores test only.

Off the track DynWalk seeds its graph with the first _INIT_PERCENT of the
stream and publishes a score for every edge (its README). On a snap_*
dataset the track fixes the split, so it must seed on the training
snapshots and publish the test snapshots alone, labelled as the track
labels them. main() is run end to end on a small track, on the CPU.
"""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

try:
    import networkx  # noqa: F401
    import pandas  # noqa: F401
    import sklearn  # noqa: F401
    import torch  # noqa: F401
    import tqdm  # noqa: F401
    import graflag_runner
    SKIP = None if hasattr(graflag_runner, "load_track") else "graflag_runner has no load_track (install libs/graflag_runner)"
except ImportError as e:
    SKIP = f"needs networkx, pandas, scikit-learn, torch, tqdm and graflag_runner: {e}"


def toy_track():
    """Three training snapshots of 10 edges, three test ones of 8 normal + 2 injected."""
    pairs = [(i, j) for i in range(20) for j in range(i + 1, 20)]
    order = sorted(pairs, key=lambda p: (p[0] * 7 + p[1] * 13) % 101)  # a fixed, mixed order
    rows, t = [], 0
    for k in range(6):
        for n in range(10):
            u, v = order.pop(0)
            label = int(k >= 3 and n in (4, 9))
            rows.append((u, v, t, k, label))
            t += 1
    info = {"graph": "uci", "rate": 0.25, "data_seed": 0, "nodes": 20, "normal_edges": 54, "snapshots": 6,
            "first_test_snapshot": 3, "train_snapshots": 3, "train_edges": 30, "test_normal_edges": 24,
            "injected_edges": 6}
    return rows, info


@unittest.skipIf(SKIP, SKIP)
class DynwalkOnTheTrack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        data, exp = Path(cls.tmp.name) / "snap_uci_inj25", Path(cls.tmp.name) / "exp"
        data.mkdir(), exp.mkdir()
        cls.rows, info = toy_track()
        text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in cls.rows)
        (data / "edges.csv").write_text(text)
        (data / "track.json").write_text(json.dumps(dict(info, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
        env = {"DATA": str(data), "EXP": str(exp), "_EPOCHS": "2", "_NUMBER_WALKS": "2", "_N_CLUSTERS": "2",
               "_GPU": "-1", "_SEED": "1", "_INIT_PERCENT": "0.9"}
        spec = importlib.util.spec_from_file_location("dynwalk_train", ROOT / "methods" / "dynwalk" / "train_graflag.py")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(os.environ, env):
            spec.loader.exec_module(module)
            module.main()
        cls.results = json.loads((exp / "results.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_the_test_snapshots_are_published(self):
        test = [r for r in self.rows if r[3] >= 3]
        self.assertEqual(self.results["edges"], [[r[0], r[1]] for r in test])
        self.assertEqual(self.results["ground_truth"], [r[4] for r in test])
        self.assertEqual(len(self.results["scores"]), len(test))

    def test_the_summary_says_test_and_what_it_was_fitted_on(self):
        info = self.results["metadata"]["summary"]["dataset_info"]
        self.assertEqual(info["scored_split"], "test")
        self.assertEqual(info["scored_samples"], 30)
        # The training snapshots, not _INIT_PERCENT (set to 0.9 here) of the stream.
        self.assertEqual(info["fitted_on_edges"], 30)
        self.assertEqual(info["track"]["graph"], "uci")


if __name__ == "__main__":
    unittest.main()
