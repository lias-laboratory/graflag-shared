"""tables.py: which run fills a cell, what it counts as, and the rank test.

    cd graflag-shared/benchmark && python3 -m unittest test_tables -v
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tables  # noqa: E402


def run(method="bond_dominant", dataset="bond_books", seed=0, label="phase-a",
        status="completed", auc=0.7, failed=0, exp=None, **more):
    r = {"method": method, "dataset": dataset, "label": label, "status": status,
         "params": dict(more.pop("params", {}), SEED=seed),
         "experiment": exp or f"exp__{method}__{dataset}__{label}__{seed}",
         "metrics": {"auc_roc": auc, "auc_pr": auc / 10, "precision_at_k": auc / 5},
         "verify": {"failed": failed, "findings": [{"level": "ERROR", "message": "every score is the same value"}] if failed else []}}
    r.update(more)
    return r


def skipped(reason, seed, method="bond_gaan", dataset="bond_inj_flickr", label="phase-a"):
    return {"method": method, "dataset": dataset, "label": label, "params": {"SEED": seed},
            "skipped": "first seed ran out", "skip_reason": reason}


def build(rows, seeds=tables.SEEDS, overrides=None, reasons=None, inert=()):
    return tables.cells(tables.choose(rows), seeds, tables.oom_kinds(rows),
                        overrides or {}, reasons or {}, list(inert))


class Choose(unittest.TestCase):
    def test_a_later_campaign_supersedes_phase_a_seed_by_seed(self):
        rows = [run(seed=s, auc=0.5) for s in range(5)] + [run(seed=s, auc=0.9, label="a2-alone") for s in (0, 1)]
        cell = build(rows)[("DOMINANT", "bond_books")]
        self.assertEqual(cell["labels"], ["a2-alone", "phase-a"])
        self.assertAlmostEqual(cell["auc_roc"]["mean"], (0.9 * 2 + 0.5 * 3) / 5)

    def test_unlisted_labels_never_fill_a_cell(self):
        rows = [run(auc=0.5), run(auc=0.99, label="seeds-repeat"), run(auc=0.99, label="a2-oom-cpu")]
        self.assertEqual(build(rows, seeds=(0,))[("DOMINANT", "bond_books")]["auc_roc"]["mean"], 0.5)

    def test_single_thread_f_fade_supersedes_its_threaded_rerun(self):
        rows = [run("f_fade", "anograph_iscx", auc=0.52, label="seeds"),
                run("f_fade", "anograph_iscx", auc=0.546, label="seeds-1thread")]
        self.assertEqual(build(rows, seeds=(0,))[("F-FADE", "anograph_iscx")]["auc_roc"]["mean"], 0.546)

    def test_variants_are_separate_configurations(self):
        rows = [run("midas", "anograph_darpa", params={"CORE": c}, auc=a)
                for c, a in (("normal", 0.6), ("filtering", 0.9))]
        t = build(rows, seeds=(0,))
        self.assertEqual(t[("MIDAS", "anograph_darpa")]["auc_roc"]["mean"], 0.6)
        self.assertEqual(t[("MIDAS-F", "anograph_darpa")]["auc_roc"]["mean"], 0.9)


class Outcome(unittest.TestCase):
    def test_a_run_failing_verify_gives_no_score(self):
        rows = [run(seed=0, auc=0.5, failed=1), run(seed=1, auc=0.8)]
        cell = build(rows, seeds=(0, 1))[("DOMINANT", "bond_books")]
        self.assertEqual(cell["auc_roc"]["mean"], 0.8)
        self.assertEqual(cell["scored"], 1)
        self.assertEqual(cell["not_scored"]["0"]["status"], "verify")

    def test_a_reverification_overrides_the_log(self):
        rows = [run(auc=0.59, failed=1, exp="e1")]
        cell = build(rows, seeds=(0,), overrides={"e1": 0})[("DOMINANT", "bond_books")]
        self.assertEqual(cell["auc_roc"]["mean"], 0.59)

    def test_a_failure_without_its_kind_takes_it_from_skipped_siblings(self):
        rows = [run("bond_gaan", "bond_inj_flickr", status="failed")] + [skipped("gpu_memory", s) for s in range(1, 5)]
        cell = build(rows)[("GAAN", "bond_inj_flickr")]
        self.assertIsNone(cell["auc_roc"])
        self.assertEqual({v["status"] for v in cell["not_scored"].values()}, {"oom_gpu"})
        self.assertEqual(tables.fmt_cell(cell), "OOM-GPU")

    def test_time_outs_and_host_memory(self):
        a = run(status="stopped", timed_out=True)
        b = run(dataset="bond_enron", status="failed", resource_limit="host_memory")
        t = build([a, b], seeds=(0,))
        self.assertEqual(tables.fmt_cell(t[("DOMINANT", "bond_books")]), "OOT")
        self.assertEqual(tables.fmt_cell(t[("DOMINANT", "bond_enron")]), "OOM-host")

    def test_a_partial_cell_says_how_many_seeds_scored(self):
        rows = [run("rare", "bond_inj_cora", seed=s, auc=0.93, status="completed" if s in (2, 4) else "failed")
                for s in range(5)]
        cell = build(rows)[("RARE (structural only)", "bond_inj_cora")]
        self.assertEqual(cell["scored"], 2)
        self.assertTrue(tables.fmt_cell(cell).endswith("[2/5]"))


class Deterministic(unittest.TestCase):
    def test_one_vector_at_every_seed_is_deterministic(self):
        rows = [run("bond_scan", seed=s, auc=0.5, exp=f"s{s}") for s in range(5)]
        cell = build(rows, inert=[{f"s{s}" for s in range(6)}])[("SCAN", "bond_books")]
        self.assertTrue(cell["deterministic"])
        self.assertIn("(det.)", tables.fmt_cell(cell))

    def test_runs_outside_the_inert_group_are_not(self):
        rows = [run("bond_scan", seed=s, auc=0.5, exp=f"new{s}") for s in range(5)]
        cell = build(rows, inert=[{f"s{s}" for s in range(5)}])[("SCAN", "bond_books")]
        self.assertFalse(cell["deterministic"])


class SharedNode(unittest.TestCase):
    def test_overlap_is_the_fraction_of_the_run_covered_by_others(self):
        rows = [{"experiment": "a", "node": "n1", "method_start_ts": 0, "method_end_ts": 100},
                {"experiment": "b", "node": "n1", "method_start_ts": 50, "method_end_ts": 80},
                {"experiment": "c", "node": "n1", "method_start_ts": 70, "method_end_ts": 90},
                {"experiment": "d", "node": "n2", "method_start_ts": 0, "method_end_ts": 100}]
        tables.shared_fractions(rows)
        self.assertAlmostEqual(rows[0]["shared_fraction"], 0.4)   # 50..90, overlaps merged
        self.assertAlmostEqual(rows[3]["shared_fraction"], 0.0)


class Ranks(unittest.TestCase):
    def test_ties_share_the_average_rank(self):
        self.assertEqual(tables.rank_row({"a": 0.9, "b": 0.8, "c": 0.8, "d": 0.1}),
                         {"a": 1, "b": 2.5, "c": 2.5, "d": 4})

    def test_nemenyi_matches_demsar(self):
        # Demsar (2006), Table 5: q_0.05 = 3.164 for 10 classifiers.
        self.assertAlmostEqual(tables.nemenyi_cd(10, 8), 3.164 * math.sqrt(10 * 11 / 48), places=3)

    def test_complete_block_drops_methods_missing_a_dataset(self):
        rows = [run(m, d, auc=0.6) for m in ("bond_dominant", "bond_cola") for d in ("bond_books", "bond_enron")]
        rows.append(run("bond_gaan", "bond_books", auc=0.7))
        rows.append(run("bond_gaan", "bond_enron", status="failed", resource_limit="gpu_memory"))
        t = build(rows, seeds=(0,))
        self.assertEqual(tables.complete_block(t, ["DOMINANT", "CoLA", "GAAN"], ["bond_books", "bond_enron"]),
                         ["DOMINANT", "CoLA"])


class Reference(unittest.TestCase):
    GRAPHS = ("bond_books", "bond_disney", "bond_enron", "bond_reddit", "bond_weibo", "bond_inj_cora")

    def table(self, det_auc, ref_auc):
        rows = [run("bond_dominant", d, auc=a) for d, a in zip(self.GRAPHS, det_auc)]
        rows += [run("baselines", d, auc=a, label="baselines", params={"DETECTOR": "iforest"})
                 for d, a in zip(self.GRAPHS, ref_auc)]
        return build(rows, seeds=(0,))

    def test_baseline_rows_are_named_by_detector(self):
        t = self.table([0.6] * 6, [0.5] * 6)
        self.assertIn(("IForest", "bond_books"), t)

    def test_counts_and_the_exact_wilcoxon_p(self):
        from scipy.stats import wilcoxon
        det = [0.70, 0.65, 0.55, 0.52, 0.80, 0.6001]
        ref = [0.60, 0.66, 0.50, 0.51, 0.70, 0.6004]
        vs = tables.versus_reference(self.table(det, ref), ["DOMINANT"], ["IForest"], list(self.GRAPHS))
        c = vs["DOMINANT|IForest"]
        self.assertEqual((c["wins"], c["ties"], c["losses"]), (4, 1, 1))
        self.assertAlmostEqual(c["wilcoxon_p"], wilcoxon(det, ref, method="exact").pvalue, places=12)

    def test_only_graphs_both_scored_are_compared(self):
        rows = [run("bond_dominant", d, auc=0.7) for d in self.GRAPHS[:3]]
        rows.append(run("bond_dominant", self.GRAPHS[3], status="failed", resource_limit="gpu_memory"))
        rows += [run("baselines", d, auc=0.5, label="baselines", params={"DETECTOR": "lof"}) for d in self.GRAPHS[1:4]]
        vs = tables.versus_reference(build(rows, seeds=(0,)), ["DOMINANT"], ["LOF"], list(self.GRAPHS))
        self.assertEqual(vs["DOMINANT|LOF"]["datasets"], ["bond_disney", "bond_enron"])

    def test_reference_rows_are_kept_out_of_the_rank_test(self):
        det, ref = tables.split_reference(["CoLA", "Degree", "DOMINANT", "IForest", "LOF", "Random"])
        self.assertEqual(det, ["CoLA", "DOMINANT"])
        self.assertEqual(ref, ["Random", "Degree", "IForest", "LOF"])


class TestSelected(unittest.TestCase):
    def test_diffgad_configurations_get_their_own_rows(self):
        rows = [run("diffgad", "bond_books", auc=0.70),
                run("diffgad", "bond_books", auc=0.55, label="baselines",
                    params={"SELECT": "mean_over_timesteps"})]
        t = build(rows, seeds=(0,))
        self.assertAlmostEqual(t[("DiffGAD (test-selected)", "bond_books")]["auc_roc"]["mean"], 0.70)
        self.assertAlmostEqual(t[("DiffGAD", "bond_books")]["auc_roc"]["mean"], 0.55)

    def test_the_test_selected_row_is_not_ranked(self):
        det, _ = tables.split_reference(["DiffGAD", "DiffGAD (test-selected)", "DOMINANT"])
        self.assertEqual(det, ["DiffGAD", "DOMINANT"])

    def test_rare_is_named_by_the_positives_it_is_evaluated_against(self):
        rows = [run("rare", "bond_inj_cora", auc=0.93),
                run("rare", "bond_inj_cora", auc=0.80, label="rare-all-labels",
                    params={"TASK": "all-anomaly"})]
        t = build(rows, seeds=(0,))
        self.assertAlmostEqual(t[("RARE (structural only)", "bond_inj_cora")]["auc_roc"]["mean"], 0.93)
        self.assertAlmostEqual(t[("RARE", "bond_inj_cora")]["auc_roc"]["mean"], 0.80)
        det, _ = tables.split_reference(["RARE", "RARE (structural only)"])
        self.assertEqual(det, ["RARE"])

    def test_two_configurations_in_one_row_are_an_error(self):
        rows = [run("diffgad", "bond_books", auc=0.70),
                run("diffgad", "bond_books", auc=0.71, params={"SELECT": "test_labels"})]
        with self.assertRaisesRegex(ValueError, "two configurations"):
            build(rows, seeds=(0,))


class Samples(unittest.TestCase):
    def test_counts_come_from_the_evaluator_and_differing_seeds_are_all_listed(self):
        rows = [run("f_fade", "anograph_darpa", seed=s, metrics={"auc_roc": 0.9, "num_samples": n,
                                                                  "num_anomalies": 7})
                for s, n in ((0, 100), (1, 100), (2, 98))]
        cell = build(rows, seeds=(0, 1, 2))[("F-FADE", "anograph_darpa")]
        self.assertEqual(tables.fmt_samples(cell), "98 (7) / 100 (7)")

    def test_an_unscored_cell_has_no_count(self):
        rows = [run("f_fade", "anograph_darpa", status="failed")]
        cell = build(rows, seeds=(0,))[("F-FADE", "anograph_darpa")]
        self.assertEqual(tables.fmt_samples(cell), "--")


class Repeats(unittest.TestCase):
    def check(self, *groups):
        return [{"repeated_seeds": [{"method": m, "dataset": "bond_inj_cora", "params": {},
                                     "vectors_per_seed": {"0": v}} for m, v in groups]}]

    def reps(self, aucs_by_method, checks, table=None):
        rows = [run(m, "bond_inj_cora", auc=a, exp=f"e-{m}-{i}")
                for m, aucs in aucs_by_method.items() for i, a in enumerate(aucs)]
        return {e["name"]: e for e in tables.repeat_rows(rows, checks, table or {})}

    def test_the_rule_fixed_in_advance(self):
        r = self.reps({"bond_gaan": [0.49, 0.49, 0.49], "bond_dominant": [0.76801, 0.76803, 0.76799],
                       "bond_adone": [0.8346, 0.8341, 0.8338]},
                      self.check(("bond_gaan", 1), ("bond_dominant", 3), ("bond_adone", 3)))
        self.assertEqual(r["GAAN"]["class"], "identical")
        self.assertEqual(r["DOMINANT"]["class"], "noise")
        self.assertEqual(r["AdONE"]["class"], "differs")
        self.assertAlmostEqual(r["AdONE"]["range"], 0.0008)

    def test_a_seed_no_check_lists_is_never_assumed_identical(self):
        r = self.reps({"bond_gaan": [0.49, 0.49]}, self.check())
        self.assertEqual(r["GAAN"]["class"], "unchecked")

    def test_runs_failing_verification_give_no_auroc_and_the_seed_sd_is_the_main_cells(self):
        rows = [run("bond_ocgnn", "bond_inj_cora", auc=0.5, failed=1, exp=f"o{i}") for i in range(3)]
        (e,) = tables.repeat_rows(rows, self.check(("bond_ocgnn", 3)), {})
        self.assertEqual((e["class"], e["verified"], e["runs"]), ("not scored", 0, 3))
        r = self.reps({"bond_adone": [0.8346, 0.8338]}, self.check(("bond_adone", 2)),
                      {("AdONE", "bond_inj_cora"): {"auc_roc": {"mean": 0.839, "sd": 0.0076, "n": 5}}})
        self.assertEqual(r["AdONE"]["seed_sd"], 0.0076)
        self.assertIn("| AdONE | Cora | 0 | 2/2 | 2 | 0.8338 to 0.8346 | 0.0008 | 0.0076 | AUROC differs |",
                      tables.repeats_markdown(list(r.values())))


class Beside(unittest.TestCase):
    def test_each_configuration_sits_beside_its_upstream_setting(self):
        base = build([run("anograph", "anograph_darpa", seed=s, label="seeds", auc=0.96,
                          params={"ALGORITHM": "anoedgel"}) for s in (0, 1)], seeds=(0, 1))
        alt = build([run("anograph", "anograph_darpa", seed=s, auc=a,
                         params={"ALGORITHM": "anoedgel", "NUM_BUCKETS": 31})
                     for s, a in ((0, 0.90), (1, 0.92))], seeds=(0, 1))
        md = tables.beside_markdown(base, alt, ["AnoEdge-L"], ["anograph_darpa", "anograph_iscx"], "prime")
        self.assertIn("| Method | DARPA | DARPA, prime | ISCX | ISCX, prime |", md)
        self.assertIn("| AnoEdge-L | 0.9600 +- 0.0000 | 0.9100 +- 0.0141 | -- | -- |", md)

    def test_prime_bucket_runs_never_fill_a_main_cell(self):
        rows = [run("anograph", "anograph_darpa", label="prime-buckets",
                    params={"ALGORITHM": "anoedgel", "NUM_BUCKETS": 31})]
        self.assertEqual(build(rows, seeds=(0,)), {})


if __name__ == "__main__":
    unittest.main()
