"""methods/generaldyg on the snapshot track: the CSV it hands upstream.

Upstream's generator reads <graph>_0.5_0.<neg>.csv (id,u,i,label) and its
DygDataset trains on the first split_indices rows (7,000 for btc_alpha).
track_input.write_track_csv() writes that file from the track; these tests
compare it with the track and check the refusals that keep a split from
falling anywhere but where the track puts it.
"""

import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
    import pandas as pd
    import graflag_runner
    SKIP = None if hasattr(graflag_runner, "load_track") else "graflag_runner has no load_track (install libs/graflag_runner)"
except ImportError as e:
    SKIP = f"needs numpy, pandas and graflag_runner: {e}"

N_TRAIN, N_TEST = 7000, 10   # btc_alpha's split, then two test snapshots of 4 normal + 1 injected


def toy_track(tmp):
    pairs = iter((i, j) for i in range(200) for j in range(i + 1, 200))
    rows = []
    for t in range(N_TRAIN):
        u, v = next(pairs)
        rows.append((u, v, t, t * 2 // N_TRAIN, 0))
    for n in range(N_TEST):
        u, v = next(pairs)
        rows.append((u, v, N_TRAIN + n, 2 + n // 5, int(n % 5 == 4)))
    info = {"graph": "btc_alpha", "rate": 0.05, "data_seed": 0, "nodes": 200, "normal_edges": N_TRAIN + 8,
            "snapshots": 4, "first_test_snapshot": 2, "train_snapshots": 2, "train_edges": N_TRAIN,
            "test_normal_edges": 8, "injected_edges": 2}
    d = Path(tmp) / "snap_btc_alpha_inj05"
    d.mkdir()
    text = "src,dst,time,snapshot,label\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)
    (d / "edges.csv").write_text(text)
    (d / "track.json").write_text(json.dumps(dict(info, edges_sha256=hashlib.sha256(text.encode()).hexdigest())))
    return graflag_runner.load_track(d)


def load_track_input():
    spec = importlib.util.spec_from_file_location("generaldyg_track_input",
                                                  ROOT / "methods" / "generaldyg" / "track_input.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(SKIP, SKIP)
class GeneralDyGTrackCsv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_track_input()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.track = toy_track(cls.tmp.name)
        cls.out = Path(cls.tmp.name) / "out"
        cls.out.mkdir()
        cls.data_set, cls.neg, cls.path = cls.module.write_track_csv(cls.track, cls.out)
        cls.csv = pd.read_csv(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def same(self, got, want):
        # Not assertEqual: on 7,010-element lists its difflib report takes minutes.
        got, want = np.asarray(got), np.asarray(want)
        self.assertEqual(got.shape, want.shape)
        bad = np.flatnonzero(got != want)
        self.assertEqual(bad.size, 0, f"{bad.size} rows differ, first at {bad[:1].tolist()}")

    def test_named_as_upstream_reads_it(self):
        self.assertEqual((self.data_set, self.neg), ("btc_alpha", "05"))
        self.assertEqual(self.path, self.out / "btc_alpha_0.5_0.05.csv")

    def test_rows_are_the_track_in_upstream_columns(self):
        self.assertEqual(list(self.csv.columns), ["id", "u", "i", "label"])
        self.same(self.csv["id"], np.arange(N_TRAIN + N_TEST))
        self.same(self.csv["u"], self.track["src"])
        self.same(self.csv["i"], self.track["dst"])
        self.same(self.csv["label"], self.track["label"])

    def test_upstreams_split_is_the_tracks(self):
        # DygDataset tests on the rows after split_indices: those must be the track's test part.
        self.assertEqual(self.csv["label"].iloc[:N_TRAIN].sum(), 0)
        self.same(self.csv["label"].iloc[N_TRAIN:], self.track["label"][~self.track["train"]])

    def refused(self, track, pattern):
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ValueError, pattern):
                self.module.write_track_csv(track, out)
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_a_graph_upstream_cannot_take_is_refused(self):
        track = copy.deepcopy(self.track)
        track["info"]["graph"] = "uci"
        self.refused(track, "uci")

    def test_a_rate_without_a_file_name_is_refused(self):
        track = copy.deepcopy(self.track)
        track["info"]["rate"] = 0.2
        self.refused(track, "0.2")

    def test_a_training_part_of_another_length_is_refused(self):
        track = copy.deepcopy(self.track)
        track["train"] = track["train"].copy()
        track["train"][N_TRAIN - 1] = False
        self.refused(track, "first 7000 rows")

    def test_a_training_part_not_first_is_refused(self):
        track = copy.deepcopy(self.track)
        track["train"] = track["train"].copy()
        track["train"][0], track["train"][N_TRAIN] = False, True
        self.refused(track, "not all of them first")


if __name__ == "__main__":
    unittest.main()
