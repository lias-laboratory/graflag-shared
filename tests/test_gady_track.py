"""methods/gady on the snapshot track: the files it hands upstream.

upstream's get_data() reads data/<graph><rate>train.npy and ...test.npy,
rows [u, i, ts, label, idx] with label 1 for a normal edge (it flips it),
edge indices from 1, and node ids from 1. write_track_data() writes them
from edges.csv in place of prepare_data.py; these tests compare them with
the track.
"""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

try:
    import graflag_runner
    SKIP = None if hasattr(graflag_runner, "load_track") else "graflag_runner has no load_track (install libs/graflag_runner)"
except ImportError as e:
    SKIP = f"needs graflag_runner: {e}"

ROWS = [
    (0, 1, 10, 0, 0), (1, 2, 11, 0, 0),
    (0, 2, 12, 1, 0), (2, 3, 13, 1, 0),
    (1, 3, 14, 2, 0), (0, 4, 14, 2, 1),
    (3, 4, 15, 3, 0), (2, 4, 15, 3, 1), (1, 4, 16, 3, 0),
]
INFO = {"graph": "uci", "rate": 0.5, "data_seed": 0, "nodes": 5, "normal_edges": 7, "snapshots": 4,
        "first_test_snapshot": 2, "train_snapshots": 2, "train_edges": 4, "test_normal_edges": 3,
        "injected_edges": 2}


def load_data_loader():
    spec = importlib.util.spec_from_file_location("gady_data_loader", ROOT / "methods" / "gady" / "data_loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(SKIP, SKIP)
class GadyTrackFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = load_data_loader()
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name) / "snap_uci_inj50"
        d.mkdir()
        text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in ROWS)
        (d / "edges.csv").write_text(text)
        (d / "track.json").write_text(json.dumps(dict(INFO, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
        cls.track = graflag_runner.load_track(d)
        cls.work = Path(cls.tmp.name) / "work"
        cls.work.mkdir()
        cwd = os.getcwd()
        os.chdir(cls.work)
        try:
            cls.loader.write_track_data(cls.track, "uci", 0.5)
        finally:
            os.chdir(cwd)
        cls.train = np.load(cls.work / "data" / "uci0.5train.npy")
        cls.test = np.load(cls.work / "data" / "uci0.5test.npy")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def want(self, rows, first_idx):
        return [[u + 1, v + 1, t, 1 - y, first_idx + i] for i, (u, v, t, _, y) in enumerate(rows)]

    def test_training_rows_are_the_training_snapshots(self):
        self.assertEqual(self.train.tolist(), self.want([r for r in ROWS if r[3] < 2], 1))

    def test_test_rows_hold_every_test_edge_normal_as_1(self):
        self.assertEqual(self.test.tolist(), self.want([r for r in ROWS if r[3] >= 2], 5))

    def test_node_features_cover_ids_from_1(self):
        features = np.load(self.work / "data" / "ml_uci_node.npy")
        self.assertEqual(features.shape, (INFO["nodes"] + 1, 172))
        self.assertFalse(features.any())

    def test_a_graph_upstream_does_not_know_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with self.assertRaisesRegex(ValueError, "digg"):
                    self.loader.write_track_data(self.track, "digg", 0.5)
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
