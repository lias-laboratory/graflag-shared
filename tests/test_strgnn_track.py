"""methods/strgnn on the snapshot track: the net and split it hands upstream.

Upstream reads accumulated snapshots (acc_*.npy) and a split of target
edges with snapshot ids. track_inputs() builds both from edges.csv; these
tests compare them with the track. Upstream's modules are imported inside
main(), so loading the script needs only torch and graflag_runner.
"""

import hashlib
import importlib.util
import json
import tempfile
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

# Three training snapshots, three test ones; (0, 6) and (2, 7) are injected.
ROWS = [
    (0, 1, 10, 0, 0), (1, 2, 11, 0, 0),
    (2, 3, 12, 1, 0), (3, 4, 13, 1, 0),
    (4, 5, 14, 2, 0), (0, 5, 15, 2, 0),
    (1, 3, 16, 3, 0), (0, 6, 16, 3, 1),
    (5, 6, 17, 4, 0), (2, 7, 17, 4, 1),
    (6, 7, 18, 5, 0),
]
INFO = {"graph": "uci", "rate": 0.5, "data_seed": 0, "nodes": 8, "normal_edges": 9, "snapshots": 6,
        "first_test_snapshot": 3, "train_snapshots": 3, "train_edges": 6, "test_normal_edges": 3,
        "injected_edges": 2}
WINDOW = 2


def load_strgnn():
    with mock.patch("graflag_runner.upstream", lambda *a, **k: None):
        spec = importlib.util.spec_from_file_location("strgnn_train", ROOT / "methods" / "strgnn" / "train_graflag.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def pairs(array):
    return [tuple(map(int, p)) for p in np.asarray(array)]


@unittest.skipIf(SKIP, SKIP)
class StrgnnTrackInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.strgnn = load_strgnn()
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in ROWS)
        (d / "edges.csv").write_text(text)
        (d / "track.json").write_text(json.dumps(dict(INFO, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
        cls.track = graflag_runner.load_track(d)
        cls.net, cls.split = cls.strgnn.track_inputs(cls.track, WINDOW, seed=3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_snapshot_is_the_graph_so_far_injected_edges_included(self):
        self.assertEqual(len(self.net), INFO["snapshots"])
        for k in range(INFO["snapshots"]):
            want = {(r[0], r[1]) for r in ROWS if r[3] <= k}
            want |= {(b, a) for a, b in want}
            got = set(zip(*(int_list.tolist() for int_list in self.net[k].nonzero())))
            self.assertEqual(got, want, f"snapshot {k}")
            self.assertTrue((self.net[k].data == 1).all())

    def test_training_targets_start_at_the_first_full_window(self):
        want = [r for r in ROWS if WINDOW - 1 <= r[3] < INFO["first_test_snapshot"]]
        self.assertEqual(pairs(self.split["train_pos"]), [(r[0], r[1]) for r in want])
        self.assertEqual(self.split["train_pos_id"].tolist(), [r[3] for r in want])

    def test_training_negatives_are_non_edges_of_their_snapshot(self):
        neg, ids = self.split["train_neg"], self.split["train_neg_id"]
        self.assertEqual(sorted(ids.tolist()), sorted(self.split["train_pos_id"].tolist()))
        for (i, j), k in zip(pairs(neg), ids.tolist()):
            self.assertLess(i, j)
            self.assertEqual(self.net[k][i, j], 0, f"({i}, {j}) is an edge of snapshot {k}")

    def test_the_seed_fixes_the_negatives(self):
        # _SEED reaches the draw: the library's own draw at seed 3, not at its default.
        _, want = graflag_runner.track_snapshot_split(self.track, first_target=WINDOW - 1, seed=3)
        np.testing.assert_array_equal(self.split["train_neg"], want["train_neg"])
        _, other = graflag_runner.track_snapshot_split(self.track, first_target=WINDOW - 1, seed=0)
        self.assertFalse(np.array_equal(other["train_neg"], want["train_neg"]), "seeds 0 and 3 drew alike")

    def test_test_targets_are_the_normal_and_injected_test_edges(self):
        test = [r for r in ROWS if r[3] >= INFO["first_test_snapshot"]]
        self.assertEqual(pairs(self.split["test_pos"]), [(r[0], r[1]) for r in test if r[4] == 0])
        self.assertEqual(self.split["test_pos_id"].tolist(), [r[3] for r in test if r[4] == 0])
        self.assertEqual(pairs(self.split["test_neg"]), [(r[0], r[1]) for r in test if r[4] == 1])
        self.assertEqual(self.split["test_neg_id"].tolist(), [r[3] for r in test if r[4] == 1])

    def test_a_window_with_no_training_target_is_refused(self):
        # By the check, not by np.concatenate([]) failing further on.
        with self.assertRaisesRegex(ValueError, "leaves no training snapshot"):
            self.strgnn.track_inputs(self.track, INFO["first_test_snapshot"] + 1, seed=3)


if __name__ == "__main__":
    unittest.main()
