"""methods/addgraph: an injected test edge is an edge of its snapshot.

The *_snapshot files hold every normal test edge in the adjacency and no
injected one, so checking whether a test edge is in its own snapshot's
adjacency scored AUROC 1.0 on uci_snapshot. AddGraph embeds that very
snapshot to score the edge; on uci_snapshot, putting the injected edges into
the adjacency moved its AUROC from 0.84 to 0.81 (seeds 0 to 2). These tests
hold the fix in place.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

try:
    import scipy.sparse as sp
    import torch  # noqa: F401  (train_graflag.py imports it)
    import graflag_runner  # noqa: F401
    SPEC = importlib.util.spec_from_file_location("addgraph_train", ROOT / "methods" / "addgraph" / "train_graflag.py")
    ag = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(ag)
    SKIP = None
except ImportError as e:  # the contract suite runs without torch too
    SKIP = f"needs torch, scipy and graflag_runner: {e}"


def cumulative(n=6, T=4):
    """T cumulative snapshots: edge (i, i+1) appears at snapshot i % T."""
    dense = np.zeros((T, n, n), dtype=np.float32)
    for i in range(n - 1):
        dense[i % T:, i, i + 1] = dense[i % T:, i + 1, i] = 1
    return dense


@unittest.skipIf(SKIP, SKIP)
class InjectedEdgesInTheAdjacency(unittest.TestCase):
    def test_cumulative_series_gets_the_edge_from_its_snapshot_on(self):
        dense = cumulative()
        snaps, added = ag.add_injected_edges([sp.csr_matrix(a) for a in dense], np.array([[0, 5]]), np.array([2]))
        got = [s.toarray() for s in snaps]
        for t in range(4):
            want = 1 if t >= 2 else 0
            self.assertEqual((got[t][0, 5], got[t][5, 0]), (want, want), f"snapshot {t}")
        self.assertEqual(added, 4)
        # nothing else changed
        for t in range(4):
            g = got[t].copy(); g[0, 5] = g[5, 0] = 0
            np.testing.assert_array_equal(g, dense[t])

    def test_a_series_of_windows_gets_it_in_its_own_snapshot_only(self):
        windows = np.zeros((3, 4, 4), dtype=np.float32)
        windows[0, 0, 1] = windows[0, 1, 0] = 1   # gone from snapshot 1: not cumulative
        windows[1, 2, 3] = windows[1, 3, 2] = 1
        snaps, added = ag.add_injected_edges([sp.csr_matrix(a) for a in windows], np.array([[1, 3]]), np.array([1]))
        self.assertFalse(ag.is_cumulative([sp.csr_matrix(a) for a in windows]))
        self.assertEqual([s.toarray()[1, 3] for s in snaps], [0, 1, 0])
        self.assertEqual(added, 2)

    def test_an_edge_already_there_adds_nothing(self):
        dense = cumulative()
        _, added = ag.add_injected_edges([sp.csr_matrix(a) for a in dense], np.array([[0, 1]]), np.array([0]))
        self.assertEqual(added, 0)

    def test_load_data_puts_them_in(self):
        dense = cumulative()
        with tempfile.TemporaryDirectory() as d:
            np.save(Path(d) / "acc_graph.npy", dense)
            pairs = lambda *e: np.array(e, dtype=np.int64).T  # (2, N), as the converter writes
            np.savez(Path(d) / "split.npz",
                     train_pos=pairs((0, 1)), train_neg=pairs((0, 3)),
                     test_pos=pairs((3, 4)), test_neg=pairs((0, 5), (1, 4)),
                     train_pos_id=np.array([0]), train_neg_id=np.array([0]),
                     test_pos_id=np.array([3]), test_neg_id=np.array([2, 3]))
            data = ag.load_data(d, {"training_ratio": 0.5})
        snaps = [s.toarray() for s in data["snapshots"]]
        # the adjacency check that scored 1.0: every test edge is now present
        for (u, v), t in zip(np.r_[data["test_pos"], data["test_neg"]], np.r_[data["test_pos_id"], data["test_neg_id"]]):
            self.assertEqual(snaps[int(t)][u, v], 1)
        self.assertEqual(data["injected_entries_added"], 6)
        self.assertEqual(snaps[0][0, 3], 0, "training negatives stay non-edges")


TRACK_ROWS = [
    (0, 1, 10, 0, 0), (1, 2, 11, 0, 0),
    (2, 3, 12, 1, 0), (0, 3, 13, 1, 0),
    (1, 3, 14, 2, 0), (0, 4, 14, 2, 1),
    (3, 4, 15, 3, 0), (2, 4, 15, 3, 1),
]
TRACK_INFO = {"graph": "uci", "rate": 0.5, "data_seed": 0, "nodes": 6, "normal_edges": 6, "snapshots": 4,
              "first_test_snapshot": 2, "train_snapshots": 2, "train_edges": 4, "test_normal_edges": 2,
              "injected_edges": 2}


@unittest.skipIf(SKIP, SKIP)
class OnTheSnapshotTrack(unittest.TestCase):
    """load_data() on a snap_* dataset: graflag_runner's split, every training snapshot a target."""

    def test_load_data_reads_the_track(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in TRACK_ROWS)
            (d / "edges.csv").write_text(text)
            (d / "track.json").write_text(json.dumps(dict(TRACK_INFO, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
            data = ag.load_data(d, {"seed": 7, "training_ratio": 0.5})
            want_snaps, want = graflag_runner.track_snapshot_split(graflag_runner.load_track(d), first_target=0, seed=7)
        self.assertEqual(data["num_snapshots"], 4)
        self.assertEqual(data["num_nodes"], 6)
        for key, value in want.items():
            np.testing.assert_array_equal(data[key], value, err_msg=key)
        self.assertEqual(data["train_pos_id"].tolist(), [0, 0, 1, 1])
        for got, expected in zip(data["snapshots"], want_snaps):
            self.assertEqual((got != expected).nnz, 0)
        self.assertEqual(data["snapshots"][2][0, 4], 1, "the injected edge is an edge of its snapshot")
        self.assertEqual(data["injected_entries_added"], 0)
        self.assertEqual(data["track"]["graph"], "uci")


if __name__ == "__main__":
    unittest.main()
