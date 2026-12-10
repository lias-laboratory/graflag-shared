"""graflag_runner.load_track: the snapshot track's one reader.

Six snapshot methods convert the same edges.csv into six inputs, so a file
that is not what track.json says must stop at the reader, not reach them in
six shapes. Each test below breaks the file one way and expects a refusal.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from graflag_runner import method

# 2 training snapshots of 2 edges, 2 test snapshots with one injected edge each.
ROWS = [
    (0, 1, 10, 0, 0), (1, 2, 11, 0, 0),
    (0, 2, 12, 1, 0), (2, 3, 13, 1, 0),
    (1, 3, 14, 2, 0), (0, 4, 14, 2, 1),
    (3, 4, 15, 3, 0), (1, 4, 15, 3, 1),
]
INFO = {"graph": "toy", "rate": 0.5, "nodes": 5, "snapshots": 4, "first_test_snapshot": 2,
        "train_snapshots": 2, "train_edges": 4, "test_normal_edges": 2, "injected_edges": 2}


def write(directory, rows=ROWS, info=INFO, header="src,dst,time,snapshot,label", sha=None):
    text = header + "\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)
    (directory / "edges.csv").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (directory / "track.json").write_text(json.dumps(dict(info, edges_sha256=sha or digest)))


class LoadTrack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def refused(self, **kwargs):
        write(self.dir, **kwargs)
        with self.assertRaises(ValueError) as cm:
            method.load_track(self.dir)
        return str(cm.exception)

    def test_reads_the_columns_and_the_training_mask(self):
        write(self.dir)
        self.assertTrue(method.is_track(self.dir))
        track = method.load_track(self.dir)
        np.testing.assert_array_equal(track["label"], [r[4] for r in ROWS])
        np.testing.assert_array_equal(track["snapshot"], [r[3] for r in ROWS])
        np.testing.assert_array_equal(track["train"], [True] * 4 + [False] * 4)
        self.assertEqual(track["info"]["graph"], "toy")
        self.assertEqual(track["src"].dtype, np.int64)

    def test_not_a_track_without_track_json(self):
        (self.dir / "edges.csv").write_text("src,dst,time,snapshot,label\n")
        self.assertFalse(method.is_track(self.dir))

    def test_a_changed_file_is_refused(self):
        self.assertIn("sha256", self.refused(sha="0" * 64))

    def test_another_header_is_refused(self):
        self.assertIn("header", self.refused(header="u,v,t,s,y"))

    def test_an_unordered_pair_is_refused(self):
        rows = list(ROWS); rows[0] = (1, 0, 10, 0, 0)
        self.assertIn("src < dst", self.refused(rows=rows))

    def test_a_node_outside_the_graph_is_refused(self):
        rows = list(ROWS); rows[0] = (0, 5, 10, 0, 0)
        self.assertIn("src < dst", self.refused(rows=rows))

    def test_snapshots_going_backwards_are_refused(self):
        rows = list(ROWS); rows[2], rows[1] = rows[1], rows[2]
        self.assertIn("snapshots must rise", self.refused(rows=rows))

    def test_an_injected_edge_in_training_is_refused(self):
        rows = list(ROWS); rows[1] = (1, 2, 11, 0, 1)
        info = dict(INFO, injected_edges=3)
        self.assertIn("training snapshots", self.refused(rows=rows, info=info))

    def test_counts_other_than_recorded_are_refused(self):
        self.assertIn("counts", self.refused(info=dict(INFO, injected_edges=1)))

    def test_a_label_other_than_0_or_1_is_refused(self):
        rows = list(ROWS); rows[5] = (0, 4, 14, 2, 2)
        self.assertIn("label", self.refused(rows=rows))



class TrackSnapshotSplit(unittest.TestCase):
    """The accumulated snapshots and split StrGNN and AddGraph read."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        write(Path(self.tmp.name))
        self.track = method.load_track(self.tmp.name)
        self.snapshots, self.split = method.track_snapshot_split(self.track, first_target=0, seed=5)

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_snapshot_is_the_graph_so_far_injected_edges_included(self):
        self.assertEqual(len(self.snapshots), INFO["snapshots"])
        for k, adj in enumerate(self.snapshots):
            want = {(r[0], r[1]) for r in ROWS if r[3] <= k}
            want |= {(b, a) for a, b in want}
            self.assertEqual(set(zip(*(x.tolist() for x in adj.nonzero()))), want, f"snapshot {k}")
            self.assertTrue((adj.data == 1).all())

    def test_every_training_edge_is_a_target_from_first_target_on(self):
        self.assertEqual([tuple(p) for p in self.split["train_pos"].tolist()],
                         [(r[0], r[1]) for r in ROWS if r[3] < 2])
        _, later = method.track_snapshot_split(self.track, first_target=1, seed=5)
        self.assertEqual(later["train_pos_id"].tolist(), [1, 1])

    def test_negatives_are_non_edges_of_their_snapshot_one_per_target(self):
        neg, ids = self.split["train_neg"], self.split["train_neg_id"]
        self.assertEqual(sorted(ids.tolist()), sorted(self.split["train_pos_id"].tolist()))
        for (i, j), k in zip(neg.tolist(), ids.tolist()):
            self.assertLess(i, j)
            self.assertEqual(self.snapshots[k][i, j], 0)

    def test_the_seed_fixes_the_negatives(self):
        _, again = method.track_snapshot_split(self.track, first_target=0, seed=5)
        np.testing.assert_array_equal(again["train_neg"], self.split["train_neg"])

    def test_test_targets_are_the_normal_then_injected_test_edges(self):
        test = [r for r in ROWS if r[3] >= 2]
        self.assertEqual([tuple(p) for p in self.split["test_pos"].tolist()], [(r[0], r[1]) for r in test if not r[4]])
        self.assertEqual([tuple(p) for p in self.split["test_neg"].tolist()], [(r[0], r[1]) for r in test if r[4]])
        self.assertEqual(self.split["test_neg_id"].tolist(), [r[3] for r in test if r[4]])

    def test_a_first_target_in_the_test_part_is_refused(self):
        for first in (-1, INFO["first_test_snapshot"]):
            with self.assertRaisesRegex(ValueError, "leaves no training snapshot"):
                method.track_snapshot_split(self.track, first_target=first)


if __name__ == "__main__":
    unittest.main()
