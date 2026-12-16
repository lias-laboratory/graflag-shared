"""tables.py: which run fills a cell, what it counts as, and the rank test.

    cd graflag-shared/benchmark && python3 -m unittest test_tables -v
"""
import json
import math
import re
import tempfile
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

    def test_a_run_that_never_started_gives_way_to_its_rerun(self):
        # The service existed but the container was never created: no status.
        rows = ([run(seed=s, auc=0.6, label="label-free") for s in (0, 1, 2)]
                + [run(seed=s, status=None, label="label-free", exp=f"first-{s}", metrics=None) for s in (3, 4)]
                + [run(seed=s, auc=0.5, label="label-free", exp=f"rerun-{s}") for s in (3, 4)])
        cell = build(rows)[("DOMINANT", "bond_books")]
        self.assertEqual(cell["scored"], 5)
        self.assertEqual(cell["experiments"]["3"], "rerun-3")

    def test_a_service_that_could_not_be_created_gives_way_to_its_rerun(self):
        # Campaign 3, 2026-12-16: graflag records a create cut off by a dropped
        # connection as failed, with this reason; the method never ran.
        first = run(label="track", status="failed", exp="first", metrics=None,
                    status_error="Could not create the service: ('Connection aborted.', "
                                 "ConnectionResetError(104, 'Connection reset by peer'))")
        cell = build([first, run(label="track", auc=0.9, exp="rerun")], seeds=(0,))[("DOMINANT", "bond_books")]
        self.assertEqual(cell["experiments"]["0"], "rerun")
        self.assertEqual(cell["scored"], 1)
        ran = run(label="track", status="failed", exp="first", metrics=None,
                  status_error="Method exited with code 1")
        cell = build([ran, run(label="track", auc=0.9, exp="rerun")], seeds=(0,))[("DOMINANT", "bond_books")]
        self.assertEqual(cell["experiments"]["0"], "first")

    def test_a_run_that_started_keeps_its_outcome_over_a_rerun(self):
        for first in ({"status": "failed"}, {"status": "running", "timed_out": True},
                      {"status": "completed", "auc": 0.6}):
            with self.subTest(first=first):
                rows = [run(label="label-free", exp="first", **first), run(label="label-free", auc=0.9, exp="rerun")]
                cell = build(rows, seeds=(0,))[("DOMINANT", "bond_books")]
                self.assertEqual(cell["experiments"]["0"], "first")

    def test_a_skipped_seed_is_not_replaced_by_a_rerun(self):
        rows = [skipped("timeout", 1, method="bond_dominant", dataset="bond_books", label="label-free"),
                run(seed=1, label="label-free", auc=0.9, exp="rerun")]
        cell = build(rows, seeds=(1,))[("DOMINANT", "bond_books")]
        self.assertEqual(cell["scored"], 0)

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

    def test_a_completed_run_never_verified_gives_no_score(self):
        # Campaign 3 (2026-12-15): the driver lost three waits and recorded no
        # verify; the share then says completed. That is not a verified run.
        lost = run(seed=0, auc=0.9, exp="lost")
        del lost["verify"]
        rows = [lost, run(seed=1, auc=0.8)]
        cell = build(rows, seeds=(0, 1))[("DOMINANT", "bond_books")]
        self.assertEqual(cell["auc_roc"]["mean"], 0.8)
        self.assertEqual(cell["not_scored"]["0"], {"status": "verify", "detail": "never verified"})
        recovered = build(rows, seeds=(0, 1), overrides={"lost": 0})[("DOMINANT", "bond_books")]
        self.assertEqual(recovered["scored"], 2)

    def test_overrides_come_from_summaries_and_recovered_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, rows = Path(tmp) / "summary.json", Path(tmp) / "recovered.jsonl"
            summary.write_text(json.dumps([{"experiment": "a", "verify": ["[INFO] 0 failed, 1 warned"]},
                                           {"experiment": "b", "verify": ["[INFO] 2 failed, 0 warned"]}]))
            rows.write_text("\n".join(json.dumps(r) for r in (
                {"experiment": "b", "status": "completed", "verify": {"failed": 0, "warned": 0}},
                {"experiment": "c", "status": "completed", "verify_error": "ManagerUnreachable: ..."},
                {"experiment": "d", "status": "completed", "verify": {"failed": 1}},
                {"experiment": "d", "status": "completed", "verify": {"failed": 0}})) + "\n")
            got = tables.load_overrides([str(summary), str(rows)])
            self.assertEqual(got, {"a": 0, "b": 0, "d": 0})
            self.assertEqual(tables.load_overrides(str(summary)), {"a": 0, "b": 2})
            self.assertEqual(tables.load_overrides([str(Path(tmp) / "absent.jsonl")]), {})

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

    def test_universal_hash_runs_and_their_controls_never_fill_a_main_cell(self):
        rows = [run("anograph", "anograph_darpa", label="universal-hash",
                    params={"ALGORITHM": "anoedgel", "HASH_FAMILY": "universal"}),
                run("anograph", "anograph_darpa", label="universal-hash-control",
                    params={"ALGORITHM": "anoedgel"})]
        self.assertEqual(build(rows, seeds=(0,)), {})


class Streams(unittest.TestCase):
    def test_sedanspot_runs_fill_the_edge_stream_cells(self):
        rows = [run("sedanspot", "anograph_iscx", seed=s, auc=0.57, label="sedanspot") for s in range(5)]
        rows += [run("sedanspot", "anograph_iscx", seed=0, auc=0.99, label="sedanspot-check")]
        cell = build(rows)[("SedanSpot", "anograph_iscx")]
        self.assertEqual(cell["scored"], 5)
        self.assertAlmostEqual(cell["auc_roc"]["mean"], 0.57)

    def test_static_recent_runs_fill_the_static_node_cells(self):
        rows = ([run("prem", "bond_books", seed=s, auc=0.43, label="static-recent") for s in range(5)]
                + [run("gadam", "bond_books", seed=s, auc=0.6, label="static-recent") for s in range(5)]
                + [run("tam", "bond_books", seed=s, auc=0.5, label="static-recent") for s in range(5)])
        table = build(rows)
        self.assertEqual(table[("PREM", "bond_books")]["scored"], 5)
        self.assertEqual(table[("GADAM", "bond_books")]["scored"], 5)
        self.assertEqual(table[("TAM", "bond_books")]["scored"], 5)

    def test_penminer_runs_fill_the_edge_stream_cells(self):
        rows = [run("penminer", "anograph_darpa", seed=s, auc=0.83, label="penminer") for s in range(5)]
        cell = build(rows)[("PENminer", "anograph_darpa")]
        self.assertEqual(cell["scored"], 5)


def track_run(method="taddy", dataset="snap_uci_inj10", seed=0, auc=0.8, label="track", **more):
    test, injected = tables.TRACK_TEST[dataset]
    r = run(method, dataset, seed=seed, auc=auc, label=label, params=more.pop("params", {}),
            scored_split=more.pop("scored_split", "test"), scored_samples=more.pop("scored_samples", test))
    r["metrics"].update(num_samples=more.pop("num_samples", test), num_anomalies=more.pop("num_anomalies", injected))
    r.update(more)
    return r


class SnapshotTrack(unittest.TestCase):
    def test_campaign_runs_fill_the_track_cells(self):
        cell = build([track_run(seed=s, auc=0.8 + s / 100) for s in range(5)])[("TADDY", "snap_uci_inj10")]
        self.assertEqual(cell["scored"], 5)
        self.assertAlmostEqual(cell["auc_roc"]["mean"], 0.82)

    def test_smoke_runs_never_fill_a_cell(self):
        self.assertEqual(build([track_run(label="track-smoke")]), {})

    def not_counted(self, row, expect):
        cell = build([row])[("TADDY", "snap_uci_inj10")]
        self.assertIsNone(cell["auc_roc"])
        self.assertEqual(cell["not_scored"]["0"]["status"], "verify")
        self.assertIn(expect, cell["not_scored"]["0"]["detail"])

    def test_a_run_publishing_more_or_fewer_edges_does_not_count(self):
        self.not_counted(track_run(scored_samples=14521), "the test part has 7,521 edges")
        self.not_counted(track_run(scored_samples=7520), "published 7520 scores")

    def test_a_run_scoring_another_split_does_not_count(self):
        self.not_counted(track_run(scored_split="all_edges"), "'all_edges', not the test part")

    def test_scores_the_evaluator_excluded_do_not_count(self):
        # Non-finite scores are dropped by the evaluator: its AUROC is then not over the test part.
        self.not_counted(track_run(num_samples=7400, num_anomalies=650), "evaluated 7400 samples with 650")

    def test_the_counts_are_the_job_makers(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "make_jobs", Path(__file__).resolve().parent / "snapshot_track" / "make_jobs.py")
        jobs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(jobs)
        self.assertEqual(tables.TRACK_TEST, jobs.TEST_EDGES)
        self.assertEqual(set(tables.TRACK), set(jobs.TEST_EDGES))
        self.assertEqual({j["dataset"] for j in jobs.campaign_jobs(jobs.CAMPAIGN_1)}, set(tables.TRACK))
        for d in tables.TRACK:
            self.assertIn(d, tables.DATASET_NAME)

    def test_the_tables_rank_over_the_datasets_every_method_scored(self):
        import json
        import tempfile
        # Four methods on every dataset, a fifth on BTC-Alpha only (as GeneralDyG
        # label-free), its as-published configuration beside it with a higher
        # AUROC, and GADY failing everywhere it ran: neither of those two may
        # enter a rank test, nor empty the shared set.
        rows = [track_run(m, d, seed=s, auc=0.5 + 0.1 * i + 0.001 * (k % 4) + s / 1000)
                for i, m in enumerate(("dynwalk", "addgraph", "taddy", "strgnn"))
                for k, d in enumerate(tables.TRACK) for s in range(5)]
        rows += [track_run("generaldyg", d, seed=s, auc=0.95, params={"SELECT": "last_epoch", "TIME_BUDGET_S": tables.TRACK_LABEL_FREE_BUDGET_S})
                 for d in tables.TRACK if "btc_alpha" in d for s in range(5)]
        rows += [track_run("generaldyg", d, seed=s, auc=0.99, params={"SELECT": "test_labels"})
                 for d in tables.TRACK if "btc_" in d for s in range(5)]
        rows += [run("gady", d, seed=s, label="track", status="failed", metrics={},
                     run_error="RuntimeError: CUDA error: device-side assert triggered")
                 for d in tables.TRACK if "btc_" in d or "uci" in d for s in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "collected.json"
            src.write_text(json.dumps(rows))
            argv = sys.argv
            sys.argv = ["tables.py", "--collected", str(src), "--out-dir", tmp, "--reasons",
                        "--reverified", str(Path(tmp) / "none.json"), "--seed-check", "--repeats", "--repeat-check"]
            try:
                self.assertEqual(tables.main(), 0)
            finally:
                sys.argv = argv
            blob = json.loads((Path(tmp) / "tables.json").read_text())
            md = (Path(tmp) / "tables.md").read_text()
        tests = blob["track_rank_tests"]
        self.assertEqual(tests["all_12"]["methods"], 4)
        by_rank = lambda t: sorted(t["average_rank"], key=t["average_rank"].get)   # tables.json sorts keys
        self.assertEqual(by_rank(tests["all_12"]), ["StrGNN", "TADDY", "AddGraph", "DynWalk"])
        self.assertEqual(tests["shared"]["datasets"], [d for d in tables.TRACK if "btc_alpha" in d])
        self.assertEqual(by_rank(tests["shared"])[0], "GeneralDyG")
        for t in tests.values():
            self.assertNotIn("GeneralDyG (test-selected)", t["average_rank"])
            self.assertNotIn("GADY (test-selected)", t["average_rank"])
        self.assertEqual(tests["shared"]["methods"], 5)
        self.assertEqual(blob["track_coverage"]["GeneralDyG"], 3)
        self.assertEqual(blob["track_coverage"]["GeneralDyG (test-selected)"], 6)
        self.assertEqual(blob["track_coverage"]["GADY (test-selected)"], 0)
        self.assertIn("| GeneralDyG (test-selected) | -- | -- | -- | 0.9900", md)
        self.assertIn("## Snapshot track, injected anomalies, AUROC", md)
        self.assertIn("| GeneralDyG | -- | -- | -- | 0.9500 +- 0.0000 |", md.replace("0.9500 (det.)", "0.9500 +- 0.0000"))

    def test_a_ranked_method_that_scored_nothing_does_not_empty_the_shared_set(self):
        import json
        import tempfile
        # AddGraph on BTC-Alpha only; GeneralDyG label-free out of time on
        # every dataset it ran: in the coverage table at 0, in no rank test.
        rows = [track_run(m, d, seed=s, auc=0.5 + 0.1 * i + 0.001 * (k % 4) + s / 1000)
                for i, m in enumerate(("dynwalk", "taddy", "strgnn"))
                for k, d in enumerate(tables.TRACK) for s in range(5)]
        rows += [track_run("addgraph", d, seed=s, auc=0.9 + s / 1000)
                 for d in tables.TRACK if "btc_alpha" in d for s in range(5)]
        rows += [run("generaldyg", d, seed=0, label="track", status="stopped", metrics={}, timed_out=True,
                     params={"SELECT": "last_epoch", "TIME_BUDGET_S": tables.TRACK_LABEL_FREE_BUDGET_S})
                 for d in tables.TRACK if "btc_" in d]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "collected.json"
            src.write_text(json.dumps(rows))
            argv = sys.argv
            sys.argv = ["tables.py", "--collected", str(src), "--out-dir", tmp, "--reasons",
                        "--reverified", str(Path(tmp) / "none.json"), "--seed-check", "--repeats", "--repeat-check"]
            try:
                self.assertEqual(tables.main(), 0)
            finally:
                sys.argv = argv
            blob = json.loads((Path(tmp) / "tables.json").read_text())
        tests = blob["track_rank_tests"]
        self.assertEqual(blob["track_coverage"]["GeneralDyG"], 0)
        self.assertIn("shared", tests)
        self.assertEqual(tests["shared"]["datasets"], [d for d in tables.TRACK if "btc_alpha" in d])
        self.assertEqual(sorted(tests["shared"]["average_rank"]), ["AddGraph", "DynWalk", "StrGNN", "TADDY"])


def organic_run(method="dyglib_tgn", dataset="snap_wikipedia", seed=0, auc=0.8, **more):
    test, labelled = tables.TRACK_ORGANIC_TEST[dataset]
    r = run(method, dataset, seed=seed, auc=auc, label="track",
            params=more.pop("params", {"TIME_BUDGET_S": tables.TRACK_LABEL_FREE_BUDGET_S}),
            scored_split=more.pop("scored_split", "test"), scored_samples=more.pop("scored_samples", test))
    r["metrics"].update(num_samples=more.pop("num_samples", test), num_anomalies=more.pop("num_anomalies", labelled))
    r.update(more)
    return r


DYGLIB = ("dyglib_jodie", "dyglib_dyrep", "dyglib_tgn", "dyglib_tgat", "dyglib_cawn", "dyglib_tcl",
          "dyglib_graphmixer", "dyglib_dygformer")


def make_jobs():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_jobs", Path(__file__).resolve().parent / "snapshot_track" / "make_jobs.py")
    jobs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jobs)
    return jobs


class OrganicTrack(unittest.TestCase):
    """Campaign 3: the track's organic regime, its own tables and its own rank test."""

    def test_a_run_publishing_the_test_part_counts(self):
        cell = build([organic_run(seed=s, auc=0.7 + s / 100) for s in range(5)])[("TGN", "snap_wikipedia")]
        self.assertEqual(cell["scored"], 5)

    def not_counted(self, row, expect):
        cell = build([row])[("TGN", "snap_wikipedia")]
        self.assertIsNone(cell["auc_roc"])
        self.assertEqual(cell["not_scored"]["0"]["status"], "verify")
        self.assertIn(expect, cell["not_scored"]["0"]["detail"])

    def test_a_run_publishing_more_or_fewer_interactions_does_not_count(self):
        self.not_counted(organic_run(scored_samples=78736), "the test part has 78,737")
        self.not_counted(organic_run(scored_samples=157474), "published 157474 scores")

    def test_labels_the_evaluator_did_not_see_do_not_count(self):
        self.not_counted(organic_run(num_anomalies=103), "with 103 anomalies")

    def test_the_counts_and_datasets_are_the_job_makers(self):
        jobs = make_jobs()
        self.assertEqual(tables.TRACK_ORGANIC_TEST, jobs.ORGANIC_TEST)
        self.assertEqual(set(tables.TRACK_ORGANIC), set(jobs.ORGANIC_TEST))
        self.assertEqual({j["dataset"] for j in jobs.campaign3_jobs()}, set(tables.TRACK) | set(tables.TRACK_ORGANIC))
        for d in tables.TRACK_ORGANIC:
            self.assertIn(d, tables.DATASET_NAME)

    def test_every_campaign3_configuration_has_a_name(self):
        names = {tables.display_name(dict(j, params=dict(j["params"]))) for j in make_jobs().campaign3_jobs()}
        self.assertEqual(names, {"JODIE", "DyRep", "TGN", "TGAT", "CAWN", "TCL", "GraphMixer", "DyGFormer",
                                 "NetWalk"})

    def test_each_regime_is_ranked_on_its_own(self):
        # Campaign 1's methods on the injected datasets, NetWalk on all but digg,
        # the eight DyGLib models on every dataset of both regimes.
        rows = [track_run(m, d, seed=s, auc=0.5 + 0.03 * i + 0.001 * (k % 4) + s / 1000)
                for i, m in enumerate(("dynwalk", "taddy", "strgnn") + DYGLIB)
                for k, d in enumerate(tables.TRACK) for s in range(5)]
        rows += [track_run("netwalk", d, seed=s, auc=0.6 + s / 1000, params={})
                 for d in tables.TRACK if "digg" not in d for s in range(5)]
        rows += [organic_run(m, d, seed=s, auc=0.9 - 0.04 * i + 0.002 * k + s / 1000)
                 for i, m in enumerate(DYGLIB) for k, d in enumerate(tables.TRACK_ORGANIC) for s in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "collected.json"
            src.write_text(json.dumps(rows))
            argv = sys.argv
            sys.argv = ["tables.py", "--collected", str(src), "--out-dir", tmp, "--reasons",
                        "--reverified", str(Path(tmp) / "none.json"), "--seed-check", "--repeats", "--repeat-check"]
            try:
                self.assertEqual(tables.main(), 0)
            finally:
                sys.argv = argv
            blob = json.loads((Path(tmp) / "tables.json").read_text())
            md = (Path(tmp) / "tables.md").read_text()
            tex = (Path(tmp) / "tables.tex").read_text()
        organic, injected = blob["track_organic_rank_tests"], blob["track_rank_tests"]
        self.assertEqual(organic["all_3"]["datasets"], tables.TRACK_ORGANIC)
        by_rank = lambda t: sorted(t["average_rank"], key=t["average_rank"].get)
        self.assertEqual(by_rank(organic["all_3"]), ["JODIE", "DyRep", "TGN", "TGAT", "CAWN", "TCL",
                                                     "GraphMixer", "DyGFormer"])
        self.assertNotIn("shared", organic)
        for t in injected.values():
            self.assertFalse(set(t["datasets"]) & set(tables.TRACK_ORGANIC))
        self.assertEqual(injected["all_12"]["methods"], 11)
        self.assertNotIn("NetWalk", injected["all_12"]["average_rank"])
        self.assertIn("NetWalk", injected["shared"]["average_rank"])
        self.assertEqual(blob["track_coverage"]["NetWalk"], 9)
        self.assertEqual(blob["track_organic_coverage"]["TGN"], 3)
        self.assertNotIn("TADDY", blob["track_organic_coverage"])
        self.assertIn("## Snapshot track, organic anomalies, AUROC", md)
        self.assertIn("## Snapshot track, injected anomalies, AUROC", md)
        self.assertIn(r"\label{tab:track-organic-auc-roc}", tex)
        self.assertIn(r"\label{tab:track-organic-ranks}", tex)
        self.assertIn(r"Method & Wikipedia & MOOC & Reddit \\", tex)


class Latex(unittest.TestCase):
    """tables.tex: the same cells as tables.md, set for the paper."""

    def table(self):
        rows = [run("bond_dominant", d, seed=s, auc=0.6 + s / 100) for d in ("bond_books", "bond_enron")
                for s in range(5)]
        rows += [run("rare", "bond_books", seed=s, auc=0.93, status="completed" if s in (2, 4) else "failed")
                 for s in range(5)]
        rows += [run("baselines", "bond_books", seed=s, auc=0.5, label="baselines",
                     params={"DETECTOR": "degree"}) for s in range(5)]
        rows += [run("bond_gaan", "bond_enron", seed=s, status="failed", resource_limit="gpu_memory")
                 for s in range(5)]
        return build(rows)

    def test_special_characters_are_escaped(self):
        self.assertEqual(tables.tex("gen_100 & 5% {x}"), r"gen\_100 \& 5\% \{x\}")

    def test_a_cell_keeps_every_mark_of_its_markdown_twin(self):
        t = self.table()
        self.assertEqual(tables.latex_cell(t[("DOMINANT", "bond_books")]), r".620\,{\scriptsize$\pm$.016}")
        self.assertEqual(tables.latex_cell(t[("RARE (structural only)", "bond_books")]),
                         r".930\,{\scriptsize$\pm$.000}\textsuperscript{2/5}")
        self.assertEqual(tables.latex_cell(t[("GAAN", "bond_enron")]), "OOM-G")
        self.assertEqual(tables.latex_cell(None), "--")
        rows = [run("bond_dominant", "bond_books", seed=s, auc=0.7, exp=f"d{s}") for s in range(5)]
        det = build(rows, inert=[{f"d{s}" for s in range(5)}])
        cell = det[("DOMINANT", "bond_books")]
        self.assertEqual(tables.fmt_cell(cell), "0.7000 (det.)")
        self.assertEqual(tables.latex_cell(cell), r".700\textsuperscript{\dag}")

    def test_unranked_and_reference_rows_sit_in_their_own_blocks(self):
        t = self.table()
        names = sorted({n for n, _ in t})
        tex = tables.latex_static(t, names, ["bond_books", "bond_enron"], "auc_roc", "AUROC", "tab:x")
        body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
        blocks = [[line.split(" & ")[0] for line in b.strip().splitlines()] for b in body.split(r"\midrule")]
        self.assertEqual(blocks, [["DOMINANT", "GAAN"], ["RARE (structural only)"], ["Degree"]])
        self.assertIn("evaluated against the structural anomalies only", tex)
        self.assertNotIn(r"\textbf", tex)

    def test_every_row_has_one_cell_per_column(self):
        t = self.table()
        names = sorted({n for n, _ in t})
        tex = tables.latex_static(t, names, ["bond_books", "bond_enron"], "auc_pr", "AUPRC", "tab:x")
        rows = [l for l in tex.splitlines() if l.endswith(r"\\")]
        self.assertTrue(rows)
        for line in rows:
            spans = [re.match(r"\\multicolumn\{(\d+)\}", c.strip()) for c in line[:-2].split(" & ")]
            self.assertEqual(sum(int(m.group(1)) if m else 1 for m in spans), 3, line)

    def test_streams_put_both_metrics_under_each_dataset(self):
        rows = [run("midas", d, seed=s, auc=0.8, params={"ALGORITHM": "normal"})
                for d in tables.STREAMS for s in range(5)]
        t = build(rows)
        tex = tables.latex_streams(t, ["MIDAS"], [], tables.STREAMS, "tab:s")
        self.assertIn(r"\multicolumn{2}{c}{DARPA} & \multicolumn{2}{c}{ISCX}", tex)
        self.assertIn(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", tex)
        self.assertIn(r"MIDAS & .800 & .080 & .800 & .080 \\", tex.replace(r"\,{\scriptsize$\pm$.000}", ""))

    def test_the_ranks_caption_follows_the_p_value(self):
        def test(p):
            return {"datasets": ["a", "b"], "methods": 3, "friedman_p": p, "nemenyi_cd": 2.0,
                    "alpha": 0.05, "average_rank": {"X": 1.0, "Y": 2.0, "Z": 3.0}}
        quiet = tables.latex_ranks({"k": test(0.35)}, {"X": 8}, ["X", "Y", "Z"], 8, "tab:r")
        self.assertIn("No test rejects equal performance", quiet)
        loud = tables.latex_ranks({"k": test(0.01)}, {"X": 8}, ["X", "Y", "Z"], 8, "tab:r")
        self.assertNotIn("No test rejects", loud)
        self.assertIn("rejects equal performance over 2 graphs", loud)


    def test_track_columns_are_graphs_then_rates_in_track_order(self):
        rows = [track_run("strgnn", d, seed=s, auc=0.5 + i / 100) for i, d in enumerate(tables.TRACK)
                for s in range(5)]
        t = build(rows)
        tex = tables.latex_track(t, ["StrGNN"], "auc_roc", "AUROC", "tab:t")
        self.assertIn(r"\multicolumn{3}{c}{UCI} & \multicolumn{3}{c}{BTC-Alpha} & "
                      r"\multicolumn{3}{c}{BTC-OTC} & \multicolumn{3}{c}{Digg}", tex)
        self.assertIn(r"Method & 1\% & 5\% & 10\% & 1\% & 5\% & 10\%", tex)
        row = next(l for l in tex.splitlines() if l.startswith("StrGNN &"))
        cells = row[:-2].strip().split(" & ")[1:]
        self.assertEqual(cells, [tables.latex_cell(t[("StrGNN", d)]) for d in tables.TRACK])
        self.assertTrue(cells[0].startswith(".500") and cells[-1].startswith(".610"))

    def test_cost_cells_show_gpu_only_when_used_and_say_why_a_run_has_none(self):
        used = {"cost": {"time_s": 152.4, "peak_ram_gb": 2.63, "peak_gpu_gb": 0.72}}
        self.assertEqual(tables.latex_cost_cell(used), r"152\,/\,2.6\,/\,0.7")
        idle = {"cost": {"time_s": 12.0, "peak_ram_gb": 0.41, "peak_gpu_gb": 0.01}}
        self.assertEqual(tables.latex_cost_cell(idle), r"12\,/\,0.4")
        shared = {"cost": {"time_s": 12.0, "peak_ram_gb": 0.41, "peak_gpu_gb": None, "shared_node": 0.3}}
        self.assertEqual(tables.latex_cost_cell(shared), r"12\,/\,0.4\textsuperscript{s}")
        self.assertEqual(tables.latex_cost_cell(self.table()[("GAAN", "bond_enron")]), "OOM-G")
        self.assertEqual(tables.latex_cost_cell(None), "--")

    def test_a_small_p_value_is_not_printed_as_zero(self):
        test = {"datasets": ["a", "b"], "methods": 3, "friedman_p": 6.14e-06, "nemenyi_cd": 0.96,
                "alpha": 0.05, "average_rank": {"X": 1.0, "Y": 2.0, "Z": 3.0}}
        tex = tables.latex_ranks({"k": test}, {"X": 12}, ["X", "Y", "Z"], 12, "tab:r")
        self.assertIn(r"$p = 6.1\cdot10^{-6}$", tex)
        self.assertNotIn("p = 0.00", tex)
        self.assertEqual(tables.p_tex(0.35), "0.35")

    def test_the_track_ranks_caption_counts_datasets(self):
        test = {"datasets": ["a", "b"], "methods": 3, "friedman_p": 0.01, "nemenyi_cd": 2.0,
                "alpha": 0.05, "average_rank": {"X": 1.0, "Y": 2.0, "Z": 3.0}}
        tex = tables.latex_ranks({"k": test}, {"X": 12}, ["X", "Y", "Z"], 12, "tab:r",
                                 subject="Snapshot-track detectors", unit="datasets")
        self.assertIn("Snapshot-track detectors: datasets with a verified AUROC", tex)
        self.assertIn("rejects equal performance over 2 datasets", tex)
        self.assertNotIn("graphs", tex)


class Regimes(unittest.TestCase):
    """opt-regimes: every table heading names one anomaly regime, organic or injected."""

    def test_every_dataset_has_one_regime(self):
        every = tables.STATIC + tables.GENERATED + tables.STREAMS + tables.TRACK + tables.TRACK_ORGANIC
        self.assertEqual(set(tables.REGIME), set(every))
        self.assertTrue(all(tables.REGIME[d] == "organic" for d in tables.TRACK_ORGANIC))
        self.assertEqual(set(tables.REGIME.values()), {"organic", "injected"})
        self.assertEqual([d for d in tables.STATIC if tables.REGIME[d] == "injected"],
                         ["bond_inj_cora", "bond_inj_amazon", "bond_inj_flickr"])
        self.assertTrue(all(tables.REGIME[d] == "injected" for d in tables.TRACK))
        self.assertTrue(all(tables.REGIME[d] == "organic" for d in tables.STREAMS))

    def test_a_table_over_both_regimes_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one table, one regime"):
            tables.one_regime(tables.STATIC)

    def test_no_heading_mixes_regimes(self):
        rows = [run(m, d, seed=s, auc=0.5 + 0.1 * i + 0.01 * k + s / 1000)
                for i, m in enumerate(("bond_dominant", "bond_gae", "bond_cola", "bond_done"))
                for k, d in enumerate(tables.STATIC) for s in range(5)]
        rows += [run("midas", d, seed=s, auc=0.8, params={"ALGORITHM": "normal"})
                 for d in tables.STREAMS for s in range(5)]
        rows += [track_run("taddy", d, seed=s) for d in tables.TRACK for s in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "collected.json"
            src.write_text(json.dumps(rows))
            argv = sys.argv
            sys.argv = ["tables.py", "--collected", str(src), "--out-dir", tmp, "--reasons",
                        "--reverified", str(Path(tmp) / "none.json"), "--seed-check", "--repeats", "--repeat-check"]
            try:
                self.assertEqual(tables.main(), 0)
            finally:
                sys.argv = argv
            md = (Path(tmp) / "tables.md").read_text()
            blob = json.loads((Path(tmp) / "tables.json").read_text())
        name_of = {v: k for k, v in tables.DATASET_NAME.items()}
        lines = md.splitlines()
        checked = set()
        for i, line in enumerate(lines):
            if not line.startswith(("## Static node,", "## Edge stream,", "## Graph stream", "## Snapshot track,",
                                    "## Streams,")):
                continue
            head = next(l for l in lines[i + 1:] if l.startswith("|"))
            regimes = {tables.REGIME[name_of[c.strip()]] for c in head.strip("|").split("|")[1:]}
            self.assertEqual(len(regimes), 1, line)
            regime = regimes.pop()
            self.assertIn(tables.REGIME_TEXT[regime], line)
            checked.add((line.split(",")[0], regime))
        self.assertEqual(checked, {("## Static node", "organic"), ("## Static node", "injected"),
                                   ("## Edge stream", "organic"), ("## Graph stream (time windows)", "organic"),
                                   ("## Snapshot track", "injected"), ("## Streams", "organic")})
        self.assertIn("## Ranks, static node AUROC, both regimes (all_8", md)
        regime_tests = blob["regime_rank_tests"]
        self.assertEqual(regime_tests["organic"]["datasets"], tables.STATIC[:5])
        self.assertEqual(regime_tests["injected"]["datasets"], tables.STATIC[5:])
        self.assertEqual(blob["rank_tests"]["all_8"]["datasets"], tables.STATIC)

    def test_the_latex_header_names_each_regimes_columns(self):
        tex = tables.latex_static({}, [], tables.STATIC, "auc_roc", "AUROC", "tab:x")
        self.assertIn(r" & \multicolumn{5}{c}{Organic anomalies} & \multicolumn{3}{c}{Injected anomalies} \\", tex)
        self.assertIn(r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}", tex)
        mixed = tables.latex_static({}, [], ["bond_inj_cora", "bond_books"], "auc_roc", "AUROC", "tab:x")
        self.assertIn("Method & Books & Cora", mixed)


if __name__ == "__main__":
    unittest.main()
