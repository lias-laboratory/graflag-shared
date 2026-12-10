"""python3 -B benchmark/universal_hash/test_compare.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare  # noqa: E402


def row(alg, seed, auc, family=None, ds="anograph_iscx", failed=0, recorded="asked"):
    params = {"ALGORITHM": alg, "SEED": seed}
    if family:
        params["HASH_FAMILY"] = family
    recorded = (family or "upstream") if recorded == "asked" else recorded
    return {"method": "anograph", "dataset": ds, "params": params, "status": "completed",
            "run_ok": True, "verify": {"failed": failed}, "metrics": {"auc_roc": auc},
            "method_parameters": {} if recorded is None else {"hash_family": recorded}}


def control(alg, vectors, runs=2, ds="anograph_iscx", labels=("seeds", "universal-hash-control")):
    return {"method": "anograph", "dataset": ds, "params": {"ALGORITHM": alg},
            "labels": list(labels), "runs_per_seed": {"0": runs}, "vectors_per_seed": {"0": vectors}}


UP = [row("anoedgel", s, a) for s, a in enumerate([0.95, 0.95, 0.95, 0.96, 0.94])]
# The campaign's own log also holds its controls: default family, seed 0.
UNI = [row("anoedgel", s, a, "universal") for s, a in enumerate([0.90, 0.93, 0.91, 0.92, 0.89])] \
    + [row("anoedgel", 0, 0.95)]


class Controls(unittest.TestCase):
    def test_a_control_with_two_vectors_withholds_every_universal_number(self):
        report, failed = compare(UP, UNI, {"repeated_seeds": [control("anoedgel", 2)]})
        self.assertIsNone(report)
        self.assertIn(("anograph_iscx", "anoedgel"), failed)

    def test_a_missing_control_withholds_them_too(self):
        report, failed = compare(UP, UNI, {"repeated_seeds": []})
        self.assertIsNone(report)

    def test_a_pair_without_the_control_run_is_not_a_control(self):
        # two upstream runs at seed 0 agreeing says nothing about the patched image
        report, failed = compare(UP, UNI, {"repeated_seeds": [control("anoedgel", 1, labels=("seeds",))]})
        self.assertIsNone(report)


class Image(unittest.TestCase):
    def test_a_universal_run_from_an_image_without_the_patch_is_refused(self):
        with self.assertRaises(ValueError):
            compare(UP, UNI[:4] + [row("anoedgel", 4, 0.95, "universal", recorded=None)],
                    {"repeated_seeds": [control("anoedgel", 1)]})

    def test_so_is_a_control_from_that_image(self):
        with self.assertRaises(ValueError):
            compare(UP, UNI[:5] + [row("anoedgel", 0, 0.95, recorded=None)],
                    {"repeated_seeds": [control("anoedgel", 1)]})


class Report(unittest.TestCase):
    def setUp(self):
        self.report, failed = compare(UP, UNI + [row("anoedgel", 0, 0.5, "universal", failed=1)],
                                      {"repeated_seeds": [control("anoedgel", 1)]})
        self.assertEqual(failed, {})
        self.r = self.report[0]

    def test_families_are_kept_apart_and_failed_runs_dropped(self):
        self.assertEqual(self.r["universal"]["n"], 5)
        self.assertAlmostEqual(self.r["universal"]["mean"], 0.91)
        self.assertAlmostEqual(self.r["upstream"]["mean"], 0.95)

    def test_upstream_seed_zero_outside_the_universal_range_is_reported(self):
        self.assertEqual(self.r["upstream_seed0"], 0.95)
        self.assertFalse(self.r["seed0_inside_universal_range"])

    def test_distinct_vectors_come_from_seed_check_when_seeds_coincide(self):
        sc = {"repeated_seeds": [control("anoedgel", 1)],
              "seeds_coincide": [{"method": "anograph", "dataset": "anograph_iscx",
                                  "params": {"ALGORITHM": "anoedgel", "HASH_FAMILY": "universal"},
                                  "distinct_score_vectors": 3}]}
        report, _ = compare(UP, UNI, sc)
        self.assertEqual(report[0]["universal_distinct_vectors"], 3)
        self.assertEqual(self.r["universal_distinct_vectors"], 5)


if __name__ == "__main__":
    unittest.main()
