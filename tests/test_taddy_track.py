"""methods/taddy on the snapshot track: the pickle it hands upstream.

TADDY's loader reads (rows, cols, labs, weis, headtail, train_size,
test_size, n, m) and builds each snapshot's adjacency from that snapshot's
rows. track_pickle() writes it from edges.csv; these tests compare it with
the track row by row. Upstream's code is not imported: its modules are
stubbed, since only the conversion is under test.
"""

import hashlib
import importlib.util
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch  # noqa: F401  (train_graflag.py imports it)
    import scipy  # noqa: F401
    import graflag_runner
    SKIP = None if hasattr(graflag_runner, "load_track") else "graflag_runner has no load_track (install libs/graflag_runner)"
except ImportError as e:
    SKIP = f"needs torch, scipy and graflag_runner: {e}"

ROWS = [
    (0, 1, 10, 0, 0), (1, 2, 11, 0, 0),
    (0, 2, 12, 1, 0), (2, 3, 13, 1, 0),
    (1, 3, 14, 2, 0), (0, 4, 14, 2, 1),
    (3, 4, 15, 3, 0), (1, 4, 15, 3, 1),
    (2, 4, 16, 4, 0),  # a third test snapshot: train and test sizes differ
]
INFO = {"graph": "uci", "rate": 0.5, "data_seed": 0, "nodes": 5, "normal_edges": 7, "snapshots": 5,
        "first_test_snapshot": 2, "train_snapshots": 2, "train_edges": 4, "test_normal_edges": 3,
        "injected_edges": 2}


def load_taddy():
    names = ("codes", "codes.DynamicDatasetLoader", "codes.Component", "codes.DynADModel",
             "codes.Settings", "codes.AnomalyGeneration")
    fakes = {name: types.ModuleType(name) for name in names}
    fakes["codes.DynamicDatasetLoader"].DynamicDatasetLoader = object
    fakes["codes.Component"].MyConfig = object
    fakes["codes.DynADModel"].DynADModel = type("DynADModel", (), {})
    fakes["codes.Settings"].Settings = object
    fakes["codes.AnomalyGeneration"].anomaly_generation = None
    # Only the stubs come and go: mock.patch.dict(sys.modules) would also drop
    # every module first imported during the exec (scipy.sparse among them), and
    # the next import would make a second csr_matrix class.
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(fakes)
    try:
        with mock.patch("graflag_runner.upstream", lambda *a, **k: None):
            spec = importlib.util.spec_from_file_location("taddy_train", ROOT / "methods" / "taddy" / "train_graflag.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


@unittest.skipIf(SKIP, SKIP)
class TaddyTrackPickle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taddy = load_taddy()
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in ROWS)
        (d / "edges.csv").write_text(text)
        (d / "track.json").write_text(json.dumps(dict(INFO, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
        cls.track = graflag_runner.load_track(d)
        out = d / "uci_0.5_0.5.pkl"
        cls.taddy.track_pickle(cls.track, out)
        with open(out, "rb") as f:
            cls.pickled = pickle.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_snapshot_holds_its_rows_with_their_labels(self):
        rows, cols, labs, weis, *_ = self.pickled
        self.assertEqual(len(rows), INFO["snapshots"])
        for k in range(INFO["snapshots"]):
            want = [r for r in ROWS if r[3] == k]
            self.assertEqual(list(zip(rows[k].tolist(), cols[k].tolist(), labs[k].tolist())),
                             [(r[0], r[1], r[4]) for r in want], f"snapshot {k}")
            self.assertEqual(weis[k].tolist(), [1] * len(want))

    def test_sizes(self):
        *_, train_size, test_size, n, m = self.pickled
        self.assertEqual((train_size, test_size, n, m), (2, 3, 5, 7))

    def test_headtail_is_the_training_graph_plus_self(self):
        headtail = self.pickled[4]
        train = {(r[0], r[1]) for r in ROWS if r[3] < 2}
        for node in range(5):
            want = sorted({node} | {b for a, b in train if a == node} | {a for a, b in train if b == node})
            self.assertEqual(sorted(headtail[node]), want, f"node {node}")

    def test_graph_names(self):
        self.assertEqual(self.taddy.dataset_named("btc_otc").snap_size, 2000)
        with self.assertRaises(ValueError):
            self.taddy.dataset_named("toy")



@unittest.skipIf(SKIP, SKIP)
class TaddyRecordsTheAucOfWhatItPublishes(unittest.TestCase):
    """summary.test_auc is upstream's evaluate() over the published predictions.

    graflag verify compares every AUC in the summary with the evaluator's over
    results.json; TADDY used to record none, so the check could only warn.
    """

    def test_test_auc_is_over_the_published_scores(self):
        import types as _types
        from sklearn.metrics import roc_auc_score
        taddy = load_taddy()
        preds = [np.array([0.1, 0.9, 0.2, 0.3]), np.array([0.5, 0.7, 0.6])]   # AUC 1.0, 0.0; 0.8 over both
        labels = [np.array([0, 1, 0, 0]), np.array([1, 0, 0])]

        class Fake:
            data = {"snap_test": [7, 8]}
            final_preds, final_labels, snap_ids = preds, labels, [7, 8]

            def evaluate(self, trues, predictions):   # upstream DynADModel.evaluate
                return {}, roc_auc_score(np.hstack(trues), np.hstack(predictions))

        with tempfile.TemporaryDirectory() as exp:
            with mock.patch.dict("os.environ", {"EXP": exp}):
                writer = graflag_runner.ResultWriter()
                taddy.save_results(Fake(), writer, _types.SimpleNamespace(experiment="exp"),
                                   _types.SimpleNamespace(name="uci"), taddy.Config())
            results = json.loads((Path(exp) / "results.json").read_text())
        published = roc_auc_score([v for row in results["ground_truth"] for v in row],
                                  [v for row in results["scores"] for v in row])
        self.assertAlmostEqual(results["metadata"]["summary"]["test_auc"], published, places=12)
        self.assertNotAlmostEqual(published, roc_auc_score(labels[0], preds[0]), places=3)


if __name__ == "__main__":
    unittest.main()
