"""python3 -B benchmark/rare_labels/test_compare.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import FULL, STRUCTURAL, one_run, summarise  # noqa: E402

#            node:  0  1  2  3  4  5
STRUCT_ONLY = [1, 1, 0, 0, 0, 0]
ALL_LABELS = [1, 1, 1, 1, 0, 0]


class OneRun(unittest.TestCase):
    def test_flagged_nodes_are_split_by_which_labels_count_them(self):
        r = one_run([0.9, 0.0, 0.7, 0.0, 0.5, 0.0], STRUCT_ONLY, ALL_LABELS)
        self.assertEqual((r["flagged"], r["flagged_structural"], r["flagged_other_anomaly"],
                          r["flagged_normal"]), (3, 1, 1, 1))

    def test_a_structural_anomaly_is_never_counted_as_another_kind(self):
        r = one_run([0.9, 0.8, 0.0, 0.0, 0.0, 0.0], STRUCT_ONLY, ALL_LABELS)
        self.assertEqual(r["flagged_other_anomaly"], 0)
        self.assertEqual(r["auroc_structural"], 1.0)
        self.assertEqual(r["auroc_full"], 0.75)

    def test_labels_that_do_not_nest_are_refused(self):
        with self.assertRaises(ValueError):
            one_run([0.1] * 6, [0, 0, 0, 0, 1, 0], ALL_LABELS)

    def test_lengths_that_differ_are_refused(self):
        with self.assertRaises(ValueError):
            one_run([0.1] * 5, STRUCT_ONLY, ALL_LABELS)


class Summary(unittest.TestCase):
    def run_with(self, auc):
        return {"auroc_structural": auc, "flagged_other_anomaly": 0}

    def test_largest_difference_is_over_seeds_where_both_completed(self):
        s = summarise({0: {STRUCTURAL: self.run_with(0.90), FULL: self.run_with(0.80)},
                       1: {STRUCTURAL: self.run_with(0.70), FULL: self.run_with(0.72)},
                       2: {STRUCTURAL: None, FULL: None}})
        self.assertAlmostEqual(s["largest_difference"], 0.10)
        self.assertEqual(s["at_seed"], 0)
        self.assertEqual(s["seeds_with_both"], [0, 1])
        self.assertTrue(s["same_seeds_completed"])

    def test_a_seed_refused_under_one_task_only_is_reported(self):
        s = summarise({0: {STRUCTURAL: self.run_with(0.9), FULL: None}})
        self.assertFalse(s["same_seeds_completed"])
        self.assertIsNone(s["largest_difference"])


if __name__ == "__main__":
    unittest.main()
