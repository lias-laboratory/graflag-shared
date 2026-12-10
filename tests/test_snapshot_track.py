"""datasets/build_snapshot_track.py: the shared input of the dynamic snapshot
track (benchmark/PROTOCOL.md, "Dynamic snapshot").

Each property below is one a method's number depends on: the injected edges
are cross-cluster non-edges placed among the test edges, train holds none,
and a graph's three rates share their normal edges. That an injected edge is
an edge of its snapshot is the format itself (one stream); what can still
break it is a method's adapter leaving rows out of the adjacency it builds,
which the *_snapshot copies did, so each adapter tests that on its own.
"""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_snapshot_track", ROOT / "datasets" / "build_snapshot_track.py")
track = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(track)

try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


def write_raw(path, rng, shuffle=True):
    """A uci-format file: three groups of 12 nodes, 240 interactions
    with repeats, reversed pairs, self-loops, and times out of file order.
    Group g holds the ids congruent to g mod 3, so a cluster lookup one index
    off (TADDY's labels[x - 1]) lands in another group. The groups are sparse
    enough that many non-edges lie inside a group, which the cross-cluster
    rule must then exclude."""
    rows = []
    for i in range(240):
        g = rng.integers(0, 3)
        a, b = 3 * rng.integers(0, 12, size=2) + g + 100  # groups interleave: node x-1 is another group
        if i % 50 == 0:
            b = a  # self-loop
        rows.append((a, b, 1, 1_000_000 + 10 * i))
    rows = np.array(rows)
    if shuffle:
        rows = rows[rng.permutation(len(rows))]
    with open(path, "w") as f:
        f.write("% asym positive\n% 240 36 36\n")
        for a, b, w, t in rows:
            f.write(f"{a} {b} {w} {t}\n")
    return rows


def raw_pairs_first(rows):
    """The cleaned stream the builder must produce, computed independently."""
    rows = rows[np.argsort(rows[:, 3], kind="stable")]
    seen, out = set(), []
    for a, b, _, t in rows.tolist():
        p = (min(a, b), max(a, b))
        if a == b or p in seen:
            continue
        seen.add(p)
        out.append((p, t))
    return out


class FakeEdges(unittest.TestCase):
    """The generator, exhaustively: asked for every candidate on a small
    graph, it must return exactly the cross-cluster non-edges, once each."""

    LABELS = np.array([0, 0, 1, 1, 1, 2, 0, 2, 2])  # not periodic: an index off changes the answer
    U = np.array([0, 0, 2, 3, 1, 5])
    V = np.array([1, 2, 4, 5, 6, 7])

    def candidates(self):
        n = len(self.LABELS)
        pairs = {(a, b) for a in range(n) for b in range(a + 1, n) if self.LABELS[a] != self.LABELS[b]}
        return pairs - set(zip(self.U.tolist(), self.V.tolist()))

    def test_exactly_the_cross_cluster_non_edges(self):
        want = self.candidates()
        got = track.fake_edges(self.U, self.V, len(self.LABELS), self.LABELS, len(want), np.random.default_rng(0))
        self.assertEqual(len(got), len(want))
        self.assertEqual(set(map(tuple, got.tolist())), want)

    def test_asking_for_more_than_exist_is_refused(self):
        with self.assertRaises(SystemExit):
            track.fake_edges(self.U, self.V, len(self.LABELS), self.LABELS, len(self.candidates()) + 1,
                             np.random.default_rng(0))


@unittest.skipUnless(HAVE_SKLEARN, "scikit-learn is not installed")
class SnapshotTrack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.raw_path = Path(cls.tmp.name) / "raw"
        cls.raw = write_raw(cls.raw_path, np.random.default_rng(7))
        cls.builds = {rate: track.build("uci", cls.raw_path, rate, seed=0, n_clusters=3, snapshot_size=20)
                      for rate in (0.05, 0.1, 0.3)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def columns(self, rate):
        rows, info = self.builds[rate]
        return rows.T, info

    def test_normal_edges_are_the_cleaned_raw_stream(self):
        (u, v, t, s, y), info = self.columns(0.1)
        expected = raw_pairs_first(self.raw)
        ids = np.unique([x for p, _ in expected for x in p])
        got = [((int(ids[a]), int(ids[b])), int(tt)) for a, b, tt in zip(u[y == 0], v[y == 0], t[y == 0])]
        self.assertEqual(got, expected)
        self.assertEqual(info["normal_edges"], len(expected))
        self.assertTrue((np.diff(t) >= 0).all(), "the stream is in time order")

    def test_every_edge_is_a_distinct_ordered_pair(self):
        (u, v, *_), _ = self.columns(0.3)
        self.assertTrue((u < v).all())
        self.assertEqual(len(set(zip(u.tolist(), v.tolist()))), len(u))

    def test_injected_edges_cross_clusters_and_are_not_edges(self):
        (u, v, *_ , y), info = self.columns(0.3)
        labels = track.clusters(u[y == 0], v[y == 0], info["nodes"], 3, 0)
        normal = set(zip(u[y == 0].tolist(), v[y == 0].tolist()))
        for a, b in zip(u[y == 1].tolist(), v[y == 1].tolist()):
            self.assertNotEqual(labels[a], labels[b])
            self.assertNotIn((a, b), normal)

    def test_count_and_place(self):
        for rate in self.builds:
            (u, v, t, s, y), info = self.columns(rate)
            test = s >= info["first_test_snapshot"]
            self.assertEqual(int(y.sum()), math.floor(rate * info["test_normal_edges"]))
            self.assertEqual(int(y[~test].sum()), 0, "train holds no anomaly")
            self.assertEqual(info["first_test_snapshot"], info["snapshots"] // 2)
            self.assertEqual(int((~test).sum()), info["train_edges"])

    def test_rates_share_their_normal_edges(self):
        normals = [rows[rows[:, 4] == 0] for rows, _ in self.builds.values()]
        for other in normals[1:]:
            np.testing.assert_array_equal(normals[0], other)

    def test_injected_edges_take_the_previous_edges_snapshot_and_time(self):
        (u, v, t, s, y), info = self.columns(0.3)
        start = info["train_edges"]
        for i in np.flatnonzero(y == 1):
            prev = [j for j in range(start, i) if y[j] == 0]
            j = prev[-1] if prev else next(j for j in range(start, len(y)) if y[j] == 0)
            self.assertEqual((s[i], t[i]), (s[j], t[j]))

    def test_the_data_seed_fixes_the_injection(self):
        again, _ = track.build("uci", self.raw_path, 0.3, seed=0, n_clusters=3, snapshot_size=20)
        np.testing.assert_array_equal(again, self.builds[0.3][0])
        other, _ = track.build("uci", self.raw_path, 0.3, seed=1, n_clusters=3, snapshot_size=20)
        self.assertFalse(np.array_equal(other, again))

    def test_a_rate_that_injects_nothing_is_refused(self):
        with self.assertRaises(SystemExit):
            track.build("uci", self.raw_path, 0.001, seed=0, n_clusters=3, snapshot_size=20)


if __name__ == "__main__":
    unittest.main()
