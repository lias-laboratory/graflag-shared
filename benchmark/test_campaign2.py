"""Campaign 2's job lists (snapshot_track/make_jobs.py) and the pickle build times they use.

    cd graflag-shared/benchmark && python3 -m unittest test_campaign2 -v
"""
import importlib.util
import unittest
from pathlib import Path

import tables

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / "snapshot_track" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


jobs = load("make_jobs")
pickles = load("pickle_builds")

BUILDS = {"snap_btc_alpha_inj10/0": {"build_s": 7000.0, "experiment": "exp_a", "pickle": "p"},
          "snap_btc_otc_inj01/3": {"build_s": 11000.4, "experiment": "exp_b", "pickle": "q"}}


class Campaign2Jobs(unittest.TestCase):
    def test_stage_a_is_both_methods_as_published(self):
        a = jobs.campaign2_jobs("a", BUILDS)
        gdyg = [j for j in a if j["method"] == "generaldyg"]
        gady = [j for j in a if j["method"] == "gady"]
        self.assertEqual((len(gdyg), len(gady), len(a)), (30, 45, 75))
        self.assertTrue(all(j["params"]["SELECT"] == "test_labels" and j["build"] for j in a))
        self.assertEqual({j["dataset"] for j in gdyg}, {d for d in tables.TRACK if "btc_" in d})
        self.assertEqual({j["dataset"] for j in gady}, {d for d in tables.TRACK if "digg" not in d})
        self.assertTrue(all(j["label"] == "track" and j["gpu"] and j["exclusive"] for j in a))
        # Every one of them has a display name, and the one tables.py expects.
        names = {tables.display_name(dict(j, params=dict(j["params"]))) for j in a}
        self.assertEqual(names, {"GeneralDyG (test-selected)", "GADY (test-selected)"})

    def test_stage_b_is_both_methods_label_free_on_stage_as_images(self):
        b = jobs.campaign2_jobs("b", BUILDS)
        self.assertEqual(len(b), 75)
        self.assertTrue(all(j["params"]["SELECT"] == "last_epoch" and not j["build"] for j in b))
        self.assertEqual({tables.display_name(j) for j in b}, {"GeneralDyG", "GADY"})
        # One budget for every job, so the seeds of a pair stay one configuration;
        # a reused pickle's build is charged by the method, not by a smaller budget.
        self.assertEqual({j["params"]["TIME_BUDGET_S"] for j in b}, {14400 - 900})
        self.assertEqual(len({tables.config_key(dict(j, params=dict(j["params"]))) for j in b}), 9 + 6)
        self.assertFalse(any("TIME_BUDGET_S" in j["params"] for j in jobs.campaign2_jobs("a", BUILDS)))
        a = jobs.campaign2_jobs("a", BUILDS)
        strip = lambda j: (j["method"], j["dataset"], j["params"]["SEED"])
        self.assertEqual(sorted(map(strip, a)), sorted(map(strip, b)))

    def test_only_the_two_campaign_configurations_have_names(self):
        for m in ("generaldyg", "gady"):
            for params in ({"SEED": 0, "SELECT": "last_epoch"},
                           {"SEED": 0, "SELECT": "last_epoch", "TIME_BUDGET_S": 13000},
                           {"SEED": 0, "SELECT": "test_labels", "TIME_BUDGET_S": 13500},
                           {"SEED": 0, "SELECT": "best"}, {"SEED": 0, "N_EPOCHS": 3}):
                with self.subTest(method=m, params=params), self.assertRaises(KeyError):
                    tables.display_name({"method": m, "params": params})

    def test_a_reused_pickle_is_charged_to_the_run(self):
        for stage in "ab":
            timed = {(j["dataset"], j["params"]["SEED"]): j["timeout_s"]
                     for j in jobs.campaign2_jobs(stage, BUILDS) if "timeout_s" in j}
            # GADY has no cache: on the same datasets and seeds, no deduction.
            self.assertFalse(any("timeout_s" in j for j in jobs.campaign2_jobs(stage, BUILDS)
                                 if j["method"] == "gady"))
            self.assertEqual(timed, {("snap_btc_alpha_inj10", 0): 14400 - 7000,
                                     ("snap_btc_otc_inj01", 3): 14400 - 11000})

    def test_an_impossible_build_time_is_refused(self):
        for bad in (0, -1, 14400, 20000):
            with self.assertRaisesRegex(ValueError, "build time"):
                jobs.campaign2_jobs("b", {"snap_btc_alpha_inj10/0": {"build_s": bad}})

    def test_an_unknown_stage_is_refused(self):
        with self.assertRaises(ValueError):
            jobs.campaign2_jobs("c", {})


def ev(when, what, path):
    return [f"2026-12-06 {when},000", what, path]


P = "/x/shared/datasets/snap_btc_alpha_inj10/.generaldyg/btc_alpha-neg1-seed0-track-33089daa0f3b/btc_alpha.pkl"
P3 = P.replace("seed0", "seed3")


class PickleBuilds(unittest.TestCase):
    def test_a_build_is_the_time_between_its_two_lines(self):
        table = pickles.builds([{"experiment": "e1", "events": [ev("08:39:24", "Building", P),
                                                                ev("10:41:04", "Built", P)]}])
        self.assertEqual(table, {"snap_btc_alpha_inj10/0": {
            "build_s": 7300.0, "experiment": "e1",
            "pickle": "datasets/snap_btc_alpha_inj10/.generaldyg/btc_alpha-neg1-seed0-track-33089daa0f3b/btc_alpha.pkl"}})

    def test_an_unfinished_build_left_no_pickle(self):
        self.assertEqual(pickles.builds([{"experiment": "e", "events": [ev("08:00:00", "Building", P)]}]), {})

    def test_the_last_finished_build_is_the_one_on_disk(self):
        late = {"experiment": "late", "events": [ev("09:00:00", "Building", P), ev("11:30:00", "Built", P)]}
        early = {"experiment": "early", "events": [ev("08:00:00", "Building", P), ev("10:00:00", "Built", P)]}
        other = {"experiment": "other", "events": [ev("08:00:00", "Building", P3), ev("09:00:00", "Built", P3)]}
        for records in ([late, early, other], [early, other, late]):
            table = pickles.builds(records)
            self.assertEqual(table["snap_btc_alpha_inj10/0"]["experiment"], "late")
            self.assertEqual(table["snap_btc_alpha_inj10/0"]["build_s"], 9000.0)
            self.assertEqual(table["snap_btc_alpha_inj10/3"]["build_s"], 3600.0)

    def test_a_finish_without_its_start_is_not_a_build(self):
        # A log read from its tail: the time of the build is unknown, so it is not guessed.
        self.assertEqual(pickles.builds([{"experiment": "e", "events": [ev("10:00:00", "Built", P)]}]), {})

    def test_the_probe_matches_both_versions_of_the_log(self):
        import re
        pattern = re.search(r're\.compile\(r"(.+?)"\s*\n\s*r"(.+?)"\)', pickles.PROBE)
        line = re.compile(pattern.group(1) + pattern.group(2))
        old = f"2026-12-06 08:39:24,006 - generaldyg - INFO - [INFO] Building {P} from btc_alpha_0.5_0.1.csv, generator seeded with 0"
        done_old = f"2026-12-06 10:41:04,113 - generaldyg - INFO - [OK] Built {P}"
        done_new = f"2026-12-06 10:41:04,113 - generaldyg - INFO - [OK] Built {P} in 121.7 min"
        self.assertEqual(line.search(old).group(3, 4), ("Building", P))
        self.assertEqual(line.search(done_old).group(3, 4), ("Built", P))
        self.assertEqual(line.search(done_new).group(3, 4), ("Built", P))
        self.assertIsNone(line.search(f"2026-12-06 10:41:04,113 - generaldyg - INFO - [INFO] Using {P}"))


if __name__ == "__main__":
    unittest.main()
