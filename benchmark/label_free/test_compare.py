"""python3 -B benchmark/label_free/test_compare.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import one_run, select_of, summarise  # noqa: E402


def info(free, by_t, picked=None):
    return {"auc_roc": free, "roc_by_timestep": by_t,
            "label_selected_roc": max(by_t) if picked is None else picked,
            "label_selected_timestep": by_t.index(max(by_t))}


class OneRun(unittest.TestCase):
    def test_the_gain_is_the_best_timestep_over_the_published_mean(self):
        r = one_run(info(0.60, [0.55, 0.70, 0.58, 0.62]))
        self.assertAlmostEqual(r["gain"], 0.10)
        self.assertEqual(r["selected_timestep"], 1)
        self.assertAlmostEqual(r["timesteps_above_mean"], 0.5)

    def test_a_selected_auc_that_is_not_the_best_timestep_is_refused(self):
        with self.assertRaises(ValueError):
            one_run(info(0.60, [0.55, 0.70], picked=0.65))

    def test_no_timesteps_is_refused(self):
        with self.assertRaises(ValueError):
            one_run({"auc_roc": 0.5, "roc_by_timestep": [], "label_selected_roc": 0.5,
                     "label_selected_timestep": 0})


class Summary(unittest.TestCase):
    def test_the_reproduction_check_pairs_runs_by_seed(self):
        per_seed = {0: one_run(info(0.60, [0.65, 0.70])), 2: one_run(info(0.50, [0.52, 0.51]))}
        s = summarise(per_seed, {0: 0.70, 1: 0.90, 2: 0.55})
        self.assertAlmostEqual(s["reproduces_published_within"], 0.03)
        self.assertEqual(s["as_published"]["n"], 3)
        self.assertAlmostEqual(s["gain_min"], 0.02)
        self.assertAlmostEqual(s["gain_max"], 0.10)


class Selection(unittest.TestCase):
    def test_a_run_without_select_is_the_published_configuration(self):
        self.assertEqual(select_of({"params": {"SEED": 0}}), "test_labels")
        self.assertEqual(select_of({"params": {"SELECT": "mean_over_timesteps"}}), "mean_over_timesteps")


if __name__ == "__main__":
    unittest.main()
