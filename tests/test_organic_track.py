"""datasets/build_organic_track.py: the snapshot track's organic regime.

Each property is one a method's number depends on: every interaction is
kept (the injected regime's first-occurrence rule would drop most of the
labels), the labels stay on the interactions JODIE puts them on, the split is
by time, and graflag_runner's one reader accepts the file only for an adapter
that says it takes repeated pairs.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from graflag_runner import method

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_organic_track", ROOT / "datasets" / "build_organic_track.py")
organic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(organic)

# user_id,item_id,timestamp,state_label,features: 3 users, 2 items, 28 interactions
# out of time order with ties, the pair (0, 0) repeating, and labels in both halves.
RAW = [(0, 0, t, 0) for t in range(0, 20, 2)] + [(1, 1, t, 0) for t in range(1, 20, 2)] + [
    (2, 0, 5, 1), (0, 0, 21, 0), (2, 1, 22, 0), (1, 0, 23, 1),
    (0, 1, 24, 0), (1, 1, 24, 1), (2, 0, 26, 0), (0, 0, 27, 0)]
RAW = RAW[::-1]


def write_raw(path, rows=RAW, header="user_id,item_id,timestamp,state_label,comma_separated_list_of_features"):
    path.write_text(header + "\n" + "".join(f"{u},{i},{t if isinstance(t, str) else float(t)},{y},0.1,0.2\n"
                                            for u, i, t, y in rows))


class OrganicTrack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.raw = self.dir / "toy.csv"
        write_raw(self.raw)

    def tearDown(self):
        self.tmp.cleanup()

    def built(self):
        rows, info = organic.build("wikipedia", self.raw)
        organic.write(rows, info, self.raw, self.dir / "out")
        return rows, info

    def test_every_interaction_is_kept_in_time_order(self):
        rows, info = self.built()
        self.assertEqual(len(rows), len(RAW))
        self.assertEqual(info["interactions"], len(RAW))
        self.assertEqual(info["distinct_pairs"], 6)
        times = [r[2] for r in rows]
        self.assertEqual(times, sorted(times))
        # Ties keep the file's order: (1, 1, 24) comes before (0, 1, 24) in the reversed file.
        tied = [(r[0], r[1]) for r in rows if r[2] == 24]
        self.assertEqual(tied, [(1, 3 + 1), (0, 3 + 1)])

    def test_items_follow_the_users_and_labels_stay_on_their_interaction(self):
        rows, info = self.built()
        self.assertEqual((info["users"], info["items"], info["nodes"]), (3, 2, 5))
        want = sorted(((u, 3 + i, t, y) for u, i, t, y in RAW), key=lambda r: r[2])
        self.assertEqual(sorted((r[0], r[1], r[2], r[4]) for r in rows), sorted(want))
        self.assertTrue(all(r[0] < r[1] for r in rows))

    def test_equal_snapshots_by_count_and_the_first_half_trains(self):
        rows, info = self.built()
        sizes = [sum(1 for r in rows if r[3] == s) for s in range(organic.SNAPSHOTS)]
        self.assertEqual(sizes, [2] * 14)
        self.assertEqual(info["first_test_snapshot"], 7)
        self.assertEqual(info["train_edges"], 14)
        self.assertEqual((info["train_labelled_edges"], info["test_anomalous_edges"]), (1, 2))

    def test_the_runner_reads_it_only_with_repeated_pairs(self):
        rows, info = self.built()
        out = self.dir / "out"
        with self.assertRaises(ValueError) as cm:
            method.load_track(out)
        self.assertIn("repeated pairs", str(cm.exception))
        track = method.load_track(out, repeated_pairs=True)
        self.assertEqual(int(track["label"].sum()), 3)
        self.assertEqual(int(track["train"].sum()), 14)
        self.assertEqual(json.loads((out / "track.json").read_text())["edges_sha256"],
                         track["info"]["edges_sha256"])

    def test_whole_seconds_stay_seconds(self):
        rows, info = self.built()
        self.assertEqual(info["time_unit_s"], 1.0)
        self.assertEqual(sorted(r[2] for r in rows), sorted(t for _, _, t, _ in RAW))

    def test_milliseconds_become_the_unit_exactly_and_keep_their_order(self):
        # Reddit's timestamps carry up to three decimals, read exactly: in floating
        # point 0.043 / 0.001 is 42.99..., which int() would make 42.
        raw = [(0, 0, "0.0", 0), (1, 1, "6.32", 0), (0, 1, "0.043", 0), (1, 0, "6.32", 1)] * 7
        write_raw(self.raw, rows=raw)
        rows, info = organic.build("reddit", self.raw)
        self.assertEqual(info["time_unit_s"], 0.001)
        self.assertEqual(sorted({r[2] for r in rows}), [0, 43, 6320])
        self.assertEqual([r[2] for r in rows], sorted(r[2] for r in rows))

    def test_what_is_not_jodies_format_is_refused(self):
        write_raw(self.raw, header="u,i,t,y")
        with self.assertRaises(ValueError):
            organic.build("wikipedia", self.raw)
        write_raw(self.raw, rows=RAW[:-1] + [(0, 0, "3.0005", 0)])
        with self.assertRaises(ValueError):
            organic.build("wikipedia", self.raw)
        write_raw(self.raw, rows=RAW[:-1] + [(0, 0, 3, 2)])
        with self.assertRaises(ValueError):
            organic.build("wikipedia", self.raw)


if __name__ == "__main__":
    unittest.main()
