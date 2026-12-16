#!/usr/bin/env python3
"""Build the benchmark's result tables from the campaign records (PROTOCOL.md).

    cd graflag-shared && python3 benchmark/tables.py \\
        --collected benchmark/tables/private/collected-all.json [more ...] \\
        --out-dir benchmark/tables/private

Every number in a table comes from here, never typed. The inputs are rows
written by validation/collect.py (one per run, skipped runs included); the
script decides which run fills each cell, what a run that gave no score
counts as, and how the seeds of a cell are summarised.

**Which run fills a cell.** For each configuration (method, its parameters
other than the seed, dataset) and seed, the run from the campaign that
supersedes the others (`PRIORITY`): the seeded reruns for AnoGraph, F-FADE
and MIDAS, whose seed did not reach them in Phase A; Phase A-2's runs alone
on a node for the CPU methods, whose Phase A time-outs came from sharing one;
the patched GUIDE on the generated graphs; Phase A otherwise. Labels absent
from `PRIORITY` (repeats, checks, the CPU reruns of GPU out-of-memory pairs)
never fill a main-table cell; the CPU reruns have their own table.

**What a run counts as.** A score only if it completed and passed `graflag
verify`; otherwise out of time, out of GPU or host memory, failed
verification (with the check), or failed (with the reason). Nothing is
imputed. A skipped seed takes the reason its configuration's first seed
gave.

**A cell** reports the mean and standard deviation over its scored seeds, how
many of its seeds gave a score, and "deterministic" when every scored seed
published one score vector (from validation/seed_check.py reports). Ranks
and the critical-difference test are computed per track over the datasets
every compared method scored, with each method's coverage beside them.
"""

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Higher wins for the same configuration and seed. Absent labels are ignored.
PRIORITY = {
    "seeds-midas": 9, "seeds-1thread": 9,
    "seeds": 8, "guide-patched-cost": 8,
    "a2-alone": 7, "a2-alone-cost": 7, "a2-oom-alone": 7,
    "a2b-alone": 7, "a2b-alone-cost": 7, "baselines": 7, "label-free": 7, "rare-all-labels": 7,
    "sedanspot": 7, "penminer": 7, "static-recent": 7, "track": 7,
    "phase-a": 1, "phase-a-cost": 1,
}
# F-FADE's threaded seeded runs ("seeds") are superseded by "seeds-1thread"
# through PRIORITY; AnoGraph's "seeds" runs supersede Phase A the same way.

SEEDS = (0, 1, 2, 3, 4)

STATIC = ["bond_books", "bond_disney", "bond_enron", "bond_reddit", "bond_weibo",
          "bond_inj_cora", "bond_inj_amazon", "bond_inj_flickr"]
GENERATED = ["bond_gen_100", "bond_gen_500", "bond_gen_1000", "bond_gen_5000",
             "bond_gen_10000", "bond_gen_time"]
STREAMS = ["anograph_darpa", "anograph_iscx"]
# The dynamic snapshot track (Phase B, datasets/SNAPSHOT_TRACK.md): four graphs,
# each at 1, 5 and 10% injected anomalies, one shared copy and split.
TRACK_GRAPHS = (("uci", "UCI"), ("btc_alpha", "BTC-Alpha"), ("btc_otc", "BTC-OTC"), ("digg", "Digg"))
TRACK = [f"snap_{g}_inj{r}" for g, _ in TRACK_GRAPHS for r in ("01", "05", "10")]
# The track's organic regime (decided 2026-12-11): JODIE's three graphs with every
# interaction kept and the labels they came with, read only by the methods that
# take repeated pairs (the DyGLib models). Ranked on its own, never with TRACK.
TRACK_ORGANIC_GRAPHS = (("wikipedia", "Wikipedia"), ("mooc", "MOOC"), ("reddit", "Reddit"))
TRACK_ORGANIC = [f"snap_{g}" for g, _ in TRACK_ORGANIC_GRAPHS]


# Each dataset's anomaly regime (opt-regimes, decided 2026-12-10): "organic", the
# labels the data came with (BOND's five real graphs, the labelled attacks in
# DARPA and ISCX), or "injected", anomalies written into it (BOND's Cora, Amazon
# and Flickr and its generated graphs, the snapshot track's shared generator).
# A table heading names one regime; a table never mixes them under one name.
REGIME = {**{d: "organic" for d in ("bond_books", "bond_disney", "bond_enron", "bond_reddit",
                                     "bond_weibo", *STREAMS, *TRACK_ORGANIC)},
          **{d: "injected" for d in ("bond_inj_cora", "bond_inj_amazon", "bond_inj_flickr",
                                      *GENERATED, *TRACK)}}
REGIME_TEXT = {"organic": "organic anomalies", "injected": "injected anomalies"}


def by_regime(datasets):
    """[(regime, its datasets in the given order)], organic first, empty regimes left out."""
    return [(r, [d for d in datasets if REGIME[d] == r]) for r in ("organic", "injected")
            if any(REGIME[d] == r for d in datasets)]


def one_regime(datasets):
    """The heading text of a table whose datasets share one regime; raises otherwise."""
    groups = by_regime(datasets)
    if len(groups) != 1:
        raise ValueError(f"one table, one regime: {datasets} span {[r for r, _ in groups]}")
    return REGIME_TEXT[groups[0][0]]


def _track_jobs():
    """snapshot_track/make_jobs.py, where the track's counts and budgets are fixed."""
    path = Path(__file__).resolve().parent / "snapshot_track" / "make_jobs.py"
    spec = importlib.util.spec_from_file_location("snapshot_track_make_jobs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_TRACK_JOBS = _track_jobs()
TRACK_TEST = _TRACK_JOBS.TEST_EDGES                  # {dataset: (test edges, injected edges)}
TRACK_ORGANIC_TEST = _TRACK_JOBS.ORGANIC_TEST        # {dataset: (test interactions, labelled ones)}
# A label-free GeneralDyG or GADY run's TIME_BUDGET_S (campaign 2b).
TRACK_LABEL_FREE_BUDGET_S = _TRACK_JOBS.BUDGET_S - _TRACK_JOBS.MARGIN_S

DATASET_NAME = {
    "bond_books": "Books", "bond_disney": "Disney", "bond_enron": "Enron",
    "bond_reddit": "Reddit", "bond_weibo": "Weibo", "bond_inj_cora": "Cora",
    "bond_inj_amazon": "Amazon", "bond_inj_flickr": "Flickr",
    "bond_gen_100": "gen_100", "bond_gen_500": "gen_500", "bond_gen_1000": "gen_1000",
    "bond_gen_5000": "gen_5000", "bond_gen_10000": "gen_10000", "bond_gen_time": "gen_time",
    "anograph_darpa": "DARPA", "anograph_iscx": "ISCX",
    **{f"snap_{g}_inj{r}": f"{name} {int(r)}%" for g, name in TRACK_GRAPHS for r in ("01", "05", "10")},
    **{f"snap_{g}": name for g, name in TRACK_ORGANIC_GRAPHS},
}

BOND_NAME = {
    "adone": "AdONE", "anomalous": "ANOMALOUS", "anomalydae": "AnomalyDAE",
    "card": "CARD", "cola": "CoLA", "conad": "CoNAD", "dmgd": "DMGD",
    "dominant": "DOMINANT", "done": "DONE", "gaan": "GAAN", "gadnr": "GAD-NR",
    "gae": "GAE", "guide": "GUIDE", "ocgnn": "OCGNN", "one": "ONE",
    "radar": "Radar", "scan": "SCAN",
}
OTHER_NAME = {"ada_gad": "ADA-GAD", "diffgad": "DiffGAD", "rare": "RARE",
              "huge_gad": "HUGE-GAD", "f_fade": "F-FADE",
              "sedanspot": "SedanSpot", "penminer": "PENminer",
              "prem": "PREM", "gadam": "GADAM", "tam": "TAM",
              "taddy": "TADDY", "strgnn": "StrGNN", "addgraph": "AddGraph", "dynwalk": "DynWalk",
              "netwalk": "NetWalk",
              # methods/DYGLIB.md: the eight models of one image, each a method.
              "dyglib_jodie": "JODIE", "dyglib_dyrep": "DyRep", "dyglib_tgn": "TGN",
              "dyglib_tgat": "TGAT", "dyglib_cawn": "CAWN", "dyglib_tcl": "TCL",
              "dyglib_graphmixer": "GraphMixer", "dyglib_dygformer": "DyGFormer"}
VARIANT_NAME = {
    ("midas", "normal"): "MIDAS", ("midas", "relational"): "MIDAS-R",
    ("midas", "filtering"): "MIDAS-F",
    ("anograph", "anograph"): "AnoGraph", ("anograph", "anographk"): "AnoGraph-K",
    ("anograph", "anoedgeg"): "AnoEdge-G", ("anograph", "anoedgel"): "AnoEdge-L",
    ("baselines", "random"): "Random", ("baselines", "degree"): "Degree",
    ("baselines", "iforest"): "IForest", ("baselines", "lof"): "LOF",
}
# The reference detectors (PROTOCOL.md, "Reference detectors"): shown in the
# tables, kept out of the detectors' rank test, compared with each detector.
REFERENCE = ("Random", "Degree", "IForest", "LOF")
# Shown, marked, never ranked (PROTOCOL.md): configurations that pick what
# they publish by the test labels ("Methods that select on test labels"), and
# ones evaluated against a subset of the positives ("Data and splits"). The
# comparable configuration carries the method's own name.
NOT_RANKED = ("DiffGAD (test-selected)", "GeneralDyG (test-selected)", "GADY (test-selected)",
              "RARE (structural only)")
GRAPH_STREAM = {"AnoGraph", "AnoGraph-K"}      # score time windows, not edges

STATUS_TEXT = {"oot": "out of time", "oom_gpu": "out of GPU memory",
               "oom_host": "out of host memory", "verify": "failed verification",
               "failed": "failed"}
SHORT = {"oot": "OOT", "oom_gpu": "OOM-GPU", "oom_host": "OOM-host",
         "verify": "verify", "failed": "failed"}


# ---------------------------------------------------------------- selection

def variant_params(row):
    """The parameters that make a configuration, i.e. all but the seed."""
    return {k: v for k, v in (row.get("params") or {}).items() if k != "SEED"}


def display_name(row):
    m, p = row["method"], variant_params(row)
    if m.startswith("bond_"):
        return BOND_NAME[m[5:]]
    if m == "diffgad":
        select = p.get("SELECT", "test_labels")
        if select not in ("test_labels", "mean_over_timesteps"):
            raise KeyError(f"no display name for diffgad {p}; add it to tables.py")
        return "DiffGAD" if select == "mean_over_timesteps" else "DiffGAD (test-selected)"
    if m == "generaldyg":
        # As published, or campaign 2b's label-free configuration: last_epoch
        # with its TIME_BUDGET_S (make_jobs.py). Nothing else has a name.
        published = set(p) <= {"SELECT"} and p.get("SELECT", "test_labels") == "test_labels"
        label_free = p == {"SELECT": "last_epoch", "TIME_BUDGET_S": TRACK_LABEL_FREE_BUDGET_S}
        if not (published or label_free):
            raise KeyError(f"no display name for generaldyg {p}; add it to tables.py")
        return "GeneralDyG" if label_free else "GeneralDyG (test-selected)"
    if m == "gady":
        # As published, or campaign 2b's label-free configuration: last_epoch
        # with its TIME_BUDGET_S (make_jobs.py). Nothing else has a name.
        published = set(p) <= {"SELECT"} and p.get("SELECT", "test_labels") == "test_labels"
        label_free = p == {"SELECT": "last_epoch", "TIME_BUDGET_S": TRACK_LABEL_FREE_BUDGET_S}
        if not (published or label_free):
            raise KeyError(f"no display name for gady {p}; add it to tables.py")
        return "GADY" if label_free else "GADY (test-selected)"
    if m == "rare":
        task = p.get("TASK", "struct-anomaly")
        if task not in ("struct-anomaly", "all-anomaly"):
            raise KeyError(f"no display name for rare {p}; add it to tables.py")
        return "RARE" if task == "all-anomaly" else "RARE (structural only)"
    if m in OTHER_NAME:
        return OTHER_NAME[m]
    v = p.get("ALGORITHM") or p.get("CORE") or p.get("DETECTOR")
    if (m, v) in VARIANT_NAME:
        return VARIANT_NAME[(m, v)]
    raise KeyError(f"no display name for {m} {p}; add it to tables.py")


def config_key(row):
    return (row["method"], json.dumps(variant_params(row), sort_keys=True), row["dataset"])


def never_started(row):
    """A service that was created but never ran the method.

    The runner writes `running` the moment its container starts, so a row
    with an experiment and no status at all is a deployment failure (on
    2026-12-04, one node's NVIDIA driver no longer matched its library and
    the container could not be created), not an outcome of the method.
    So is a service graflag could not create at all, which it records as
    failed with that reason (campaign 3, 2026-12-16: three creates cut off
    by a dropped connection). A run that was skipped or stopped at its time
    limit is an outcome."""
    if (row.get("status_error") or "").startswith("Could not create the service"):
        return bool(row.get("experiment")) and not row.get("skipped")
    return (bool(row.get("experiment")) and not row.get("status")
            and not row.get("skipped") and not row.get("timed_out"))


def choose(rows):
    """{(config_key, seed): row}, the highest-priority run of each seed.

    At equal priority the first row stands, except that a run which never
    started gives way to a later attempt of the same seed (PROTOCOL.md,
    "Reporting"). Every run that started keeps its outcome."""
    best = {}
    for r in rows:
        prio = PRIORITY.get(r.get("label"))
        if prio is None or "SEED" not in (r.get("params") or {}):
            continue
        key = (config_key(r), r["params"]["SEED"])
        held = best.get(key)
        if (held is None or prio > PRIORITY[held["label"]]
                or (prio == PRIORITY[held["label"]] and never_started(held) and not never_started(r))):
            best[key] = r
    return best


# ---------------------------------------------------------------- outcomes

def oom_kinds(rows):
    """config_key -> 'gpu_memory' | 'host_memory', from every row that says.

    The earliest Phase A failures predate the driver's resource_limit field;
    their skipped siblings carry the kind in skip_reason."""
    kinds = {}
    for r in rows:
        kind = r.get("resource_limit") or r.get("skip_reason")
        if kind in ("gpu_memory", "host_memory"):
            kinds[(config_key(r), r.get("label"))] = kind
    return kinds


def verify_failed(row, overrides):
    """Failed-check count, preferring a re-verification over the log's."""
    if row.get("experiment") in overrides:
        return overrides[row["experiment"]]
    return int((row.get("verify") or {}).get("failed", 0))


def failed_check(row):
    for f in (row.get("verify") or {}).get("findings", []):
        if f.get("level") in ("ERROR", "FAIL"):
            return f["message"]
    return "a verify check failed"


def track_check(row):
    """Why a completed, verified run on the snapshot track still does not count, or None.

    The rule fixed in snapshot_track/make_jobs.py before campaign 1: the run
    scores the test part (scored_split "test") and publishes exactly its
    edges, and the evaluator scores all of them with the track's anomalies
    among them (no score excluded as non-finite). The organic regime's
    datasets the same, with their labelled interactions as the anomalies."""
    want = TRACK_TEST.get(row.get("dataset")) or TRACK_ORGANIC_TEST.get(row.get("dataset"))
    if want is None:
        return None
    test, injected = want
    if row.get("scored_split") != "test":
        return f"scored split {row.get('scored_split')!r}, not the test part"
    if row.get("scored_samples") != test:
        return f"published {row.get('scored_samples')} scores; the test part has {test:,} edges"
    m = row.get("metrics") or {}
    if (m.get("num_samples"), m.get("num_anomalies")) != (test, injected):
        return (f"evaluated {m.get('num_samples')} samples with {m.get('num_anomalies')} anomalies; "
                f"the test part has {test:,} with {injected:,}")
    return None


def outcome(row, kinds, overrides, reasons):
    """(status, detail): status is 'ok' (detail: metrics) or a STATUS_TEXT key."""
    if row.get("skipped"):
        reason = row.get("skip_reason")
        status = {"timeout": "oot", "gpu_memory": "oom_gpu",
                  "host_memory": "oom_host"}.get(reason, "failed")
        return status, f"skipped: {row['skipped']}"
    st = row.get("status")
    if st == "completed":
        if row.get("experiment") not in overrides and not isinstance(row.get("verify"), dict):
            # Campaign 3 (2026-12-15): the driver lost the manager while it
            # waited, recorded the run as unreachable and went on; the run
            # completed on the cluster, unchecked. Only a verification counts.
            return "verify", "never verified"
        if verify_failed(row, overrides):
            return "verify", reasons.get(pair(row)) or failed_check(row)
        wrong = track_check(row)
        if wrong:
            return "verify", wrong
        return "ok", row.get("metrics") or {}
    if row.get("timed_out"):
        return "oot", "stopped at the time limit"
    kind = row.get("resource_limit") or kinds.get((config_key(row), row.get("label")))
    if kind == "gpu_memory":
        return "oom_gpu", "ran out of GPU memory"
    if kind == "host_memory":
        return "oom_host", "ran out of host memory"
    return "failed", reasons.get(pair(row)) or (row.get("status_error") or row.get("run_error") or "")


def pair(row):
    return f"{row['method']}/{row['dataset']}"


# ---------------------------------------------------------------- cells

def recall_at_k(m):
    v = m.get("recall_at_k")
    return m.get("precision_at_k") if v is None else v


METRICS = {"auc_roc": lambda m: m.get("auc_roc"), "auc_pr": lambda m: m.get("auc_pr"),
           "recall_at_k": recall_at_k}


def summarise(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return None
    return {"mean": statistics.mean(vals),
            "sd": statistics.stdev(vals) if len(vals) > 1 else None, "n": len(vals)}


def cells(chosen, seeds, kinds, overrides, reasons, inert):
    """{(name, dataset): cell} over the given seeds."""
    by_config = defaultdict(dict)
    for (ck, seed), r in chosen.items():
        if seed in seeds:
            by_config[ck][seed] = r
    out = {}
    for ck, runs in by_config.items():
        any_row = next(iter(runs.values()))
        name, dataset = display_name(any_row), any_row["dataset"]
        outcomes = {s: outcome(r, kinds, overrides, reasons) for s, r in runs.items()}
        ok = {s: d for s, (st, d) in outcomes.items() if st == "ok"}
        cell = {"name": name, "dataset": dataset, "method": any_row["method"],
                "seeds": len(seeds), "scored": len(ok),
                "labels": sorted({r["label"] for r in runs.values()}),
                "experiments": {str(s): runs[s].get("experiment") for s in sorted(runs)},
                "not_scored": {str(s): {"status": st, "detail": d}
                               for s, (st, d) in sorted(outcomes.items()) if st != "ok"}}
        for k, f in METRICS.items():
            cell[k] = summarise([f(m) for m in ok.values()])
        # What the evaluator kept (after excluding non-finite scores and
        # declared markers): one entry per distinct count over the scored seeds.
        cell["samples"] = [{"scored": s, "anomalies": a} for s, a in sorted(
            {(m.get("num_samples"), m.get("num_anomalies")) for m in ok.values()},
            key=lambda sa: (sa[0] is None, sa))]
        exps = {runs[s].get("experiment") for s in ok}
        cell["deterministic"] = len(ok) > 1 and any(exps <= g for g in inert)
        cell["cost"] = cost([runs[s] for s in ok])
        if (name, dataset) in out:      # two configurations, one row: say so, never overwrite
            raise ValueError(f"two configurations display as {name} on {dataset}: "
                             f"{out[(name, dataset)]['experiments']} and {cell['experiments']}")
        out[(name, dataset)] = cell
    return out


def repeat_rows(rows, checks, table, overrides=None, reasons=None):
    """Same-seed repeats beside the seed spread (PROTOCOL.md, "Seeds").

    rows: collect.py records of a repeat campaign. checks: seed_check.py
    summaries of the same runs; their `repeated_seeds` give the distinct score
    vectors at each repeated seed (over every completed run, verified or not).
    table: the main cells, for the seed spread of the same configuration.
    The class follows the rule fixed before the runs: one score vector,
    "identical"; several whose verified AUROCs agree to 4 decimals, "noise";
    otherwise "differs", reported with its AUROC range beside the seed sd. A
    seed no check lists is "unchecked", never assumed identical.
    """
    vectors = {}
    for c in checks:
        for g in c.get("repeated_seeds", []):
            key = (g["method"], json.dumps(g["params"], sort_keys=True), g["dataset"])
            for s, v in g["vectors_per_seed"].items():
                vectors[(key, s)] = v
    kinds, groups = oom_kinds(rows), defaultdict(list)
    for r in rows:
        groups[(config_key(r), str((r.get("params") or {}).get("SEED")))].append(r)
    out = []
    for (ck, seed), runs in groups.items():
        if len(runs) < 2:
            continue
        name, dataset = display_name(runs[0]), runs[0]["dataset"]
        verdicts = [outcome(r, kinds, overrides or {}, reasons or {}) for r in runs]
        aucs = sorted(m["auc_roc"] for st, m in verdicts if st == "ok" and m.get("auc_roc") is not None)
        v = vectors.get((ck, seed))
        if not aucs:
            cls = "not scored"
        elif v is None:
            cls = "unchecked"
        elif v == 1:
            cls = "identical"
        elif len({round(a, 4) for a in aucs}) == 1:
            cls = "noise"
        else:
            cls = "differs"
        out.append({"name": name, "dataset": dataset, "seed": seed, "runs": len(runs),
                    "verified": len(aucs), "score_vectors": v, "auc_roc": aucs,
                    "range": aucs[-1] - aucs[0] if aucs else None,
                    "seed_sd": ((table.get((name, dataset)) or {}).get("auc_roc") or {}).get("sd"),
                    "class": cls, "experiments": sorted(r.get("experiment") or "" for r in runs)})
    return sorted(out, key=lambda e: (e["name"], e["dataset"], e["seed"]))


REPEAT_TEXT = {"identical": "one score vector", "noise": "noise (AUROC equal to 4 decimals)",
               "differs": "AUROC differs", "unchecked": "not hashed", "not scored": "no verified run"}


def repeats_markdown(reps):
    lines = ["| Method | Dataset | Seed | Verified runs | Score vectors | AUROC (min to max) "
             "| Repeat range | Seed sd | Class |", "|---|---|---|---|---|---|---|---|---|"]
    for e in reps:
        a = e["auc_roc"]
        auc = (f"{a[0]:.4f}" if a[0] == a[-1] else f"{a[0]:.4f} to {a[-1]:.4f}") if a else "--"
        rng = "--" if e["range"] is None else f"{e['range']:.4f}"
        sd = "--" if e["seed_sd"] is None else f"{e['seed_sd']:.4f}"
        vec = "?" if e["score_vectors"] is None else str(e["score_vectors"])
        lines.append(f"| {e['name']} | {DATASET_NAME.get(e['dataset'], e['dataset'])} | {e['seed']} "
                     f"| {e['verified']}/{e['runs']} | {vec} | {auc} | {rng} | {sd} | {REPEAT_TEXT[e['class']]} |")
    return "\n".join(lines)


def cost(rows):
    t = [r["exec_time_ms"] / 1000 for r in rows if r.get("exec_time_ms")]
    mem = [r["peak_memory_mb"] / 1024 for r in rows if r.get("peak_memory_mb")]
    gpu = [r["peak_gpu_mb"] / 1024 for r in rows if r.get("peak_gpu_mb")]
    med = lambda v: statistics.median(v) if v else None   # noqa: E731
    return {"time_s": med(t), "peak_ram_gb": med(mem), "peak_gpu_gb": med(gpu),
            "shared_node": max((r.get("shared_fraction") or 0) for r in rows) if rows else None}


def shared_fractions(rows):
    """Fraction of each run's method time overlapped by another run on its node."""
    spans = defaultdict(list)
    for r in rows:
        if r.get("node") and r.get("method_start_ts") is not None and r.get("method_end_ts") is not None:
            spans[r["node"]].append((r["method_start_ts"], r["method_end_ts"], r.get("experiment")))
    for r in rows:
        a, b = r.get("method_start_ts"), r.get("method_end_ts")
        if not (r.get("node") and a is not None and b is not None and b > a):
            continue
        cuts = sorted((max(a, s), min(b, e)) for s, e, x in spans[r["node"]]
                      if x != r.get("experiment") and s < b and e > a)
        covered, end = 0.0, a
        for s, e in cuts:
            s = max(s, end)
            if e > s:
                covered += e - s
                end = e
        r["shared_fraction"] = covered / (b - a)


# ---------------------------------------------------------------- ranks

def rank_row(scores):
    """Ranks, 1 = best (highest), ties averaged. scores: {name: value}."""
    order = sorted(scores, key=lambda n: -scores[n])
    ranks, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for n in order[i:j + 1]:
            ranks[n] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def nemenyi_cd(k, n, alpha=0.05):
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, math.inf) / math.sqrt(2)
    return q * math.sqrt(k * (k + 1) / (6 * n))


def rank_test(table, names, datasets, metric="auc_roc", alpha=0.05):
    """Average ranks, Friedman p-value and Nemenyi CD over a complete block."""
    from scipy.stats import friedmanchisquare
    per = []
    for d in datasets:
        per.append(rank_row({n: table[(n, d)][metric]["mean"] for n in names}))
    avg = {n: statistics.mean(r[n] for r in per) for n in names}
    cols = [[table[(n, d)][metric]["mean"] for d in datasets] for n in names]
    p = friedmanchisquare(*cols).pvalue if len(names) >= 3 and len(datasets) >= 2 else None
    return {"metric": metric, "datasets": datasets, "methods": len(names),
            "average_rank": dict(sorted(avg.items(), key=lambda kv: kv[1])),
            "friedman_p": p, "nemenyi_cd": nemenyi_cd(len(names), len(datasets), alpha),
            "alpha": alpha}


def split_reference(names):
    """(detectors, references): the rank test sees only the first.

    NOT_RANKED configurations are in neither: they are shown, not ranked.
    """
    return ([n for n in names if n not in REFERENCE and n not in NOT_RANKED],
            [n for n in REFERENCE if n in names])


def versus_reference(table, names, references, datasets, metric="auc_roc"):
    """Each detector against each reference over the datasets both scored.

    Wins, ties and losses on the mean (a tie is equal to three decimals) and
    the two-sided exact Wilcoxon signed-rank p over the paired means, as
    PROTOCOL.md fixes it. p is None when every difference is zero.
    """
    from scipy.stats import wilcoxon
    out = {}
    for n in names:
        for r in references:
            common = [d for d in datasets if scored(table.get((n, d)), metric)
                      and scored(table.get((r, d)), metric)]
            if not common:
                continue
            a = [table[(n, d)][metric]["mean"] for d in common]
            b = [table[(r, d)][metric]["mean"] for d in common]
            wins = sum(round(x, 3) > round(y, 3) for x, y in zip(a, b))
            losses = sum(round(x, 3) < round(y, 3) for x, y in zip(a, b))
            diffs = [x - y for x, y in zip(a, b)]
            p = None
            if any(diffs):
                p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided",
                                   method="exact" if all(diffs) else "auto").pvalue)
            out[f"{n}|{r}"] = {"datasets": common, "wins": wins, "ties": len(common) - wins - losses,
                               "losses": losses, "wilcoxon_p": p}
    return out


def versus_markdown(vs, names, references):
    lines = ["| Method | " + " | ".join(f"vs {r}: W/T/L (p)" for r in references) + " |",
             "|---|" + "---|" * len(references)]
    for n in names:
        row = []
        for r in references:
            c = vs.get(f"{n}|{r}")
            row.append("--" if c is None else f"{c['wins']}/{c['ties']}/{c['losses']}"
                       + (f" ({c['wilcoxon_p']:.3f})" if c["wilcoxon_p"] is not None else ""))
        lines.append(f"| {n} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def scored(cell, metric="auc_roc"):
    return cell is not None and cell.get(metric) is not None


def complete_block(table, names, datasets, metric="auc_roc"):
    """The methods that scored every one of `datasets`."""
    return [n for n in names if all(scored(table.get((n, d)), metric) for d in datasets)]


# ---------------------------------------------------------------- rendering

def unscored_status(cell):
    """The status a cell with no score shows: failed verification wins over the rest."""
    sts = {v["status"] for v in cell["not_scored"].values()}
    return "verify" if "verify" in sts else sorted(sts)[0] if sts else "failed"


def fmt_cell(cell, metric="auc_roc"):
    if cell is None:
        return "--"
    s = cell.get(metric)
    if s is None:
        return SHORT[unscored_status(cell)]
    txt = f"{s['mean']:.4f}"
    if cell["deterministic"]:
        txt += " (det.)"
    elif s["sd"] is not None:
        txt += f" +- {s['sd']:.4f}"
    if cell["scored"] < cell["seeds"]:
        txt += f" [{cell['scored']}/{cell['seeds']}]"
    return txt


def beside_markdown(base, alt, names, datasets, alt_title, metric="auc_roc"):
    """Each configuration's main cell beside the same configuration under `alt`."""
    head = "| Method | " + " | ".join(f"{DATASET_NAME[d]} | {DATASET_NAME[d]}, {alt_title}"
                                    for d in datasets) + " |"
    lines = [head, "|---|" + "---|---|" * len(datasets)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(
            f"{fmt_cell(base.get((n, d)), metric)} | {fmt_cell(alt.get((n, d)), metric)}"
            for d in datasets) + " |")
    return "\n".join(lines)


def markdown(table, names, datasets, metric):
    head = "| Method | " + " | ".join(DATASET_NAME[d] for d in datasets) + " |"
    rule = "|---|" + "---|" * len(datasets)
    lines = [head, rule]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt_cell(table.get((n, d)), metric) for d in datasets) + " |")
    return "\n".join(lines)


def fmt_samples(cell):
    if not cell or not cell.get("samples"):
        return "--"
    def one(c):
        if c["scored"] is None:
            return "?"
        return f"{c['scored']:,}" + (f" ({c['anomalies']:,})" if c["anomalies"] is not None else "")
    return " / ".join(one(c) for c in cell["samples"])


def samples_markdown(table, names, datasets):
    head = "| Method | " + " | ".join(DATASET_NAME[d] for d in datasets) + " |"
    lines = [head, "|---|" + "---|" * len(datasets)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt_samples(table.get((n, d))) for d in datasets) + " |")
    return "\n".join(lines)


def cost_markdown(table, names, datasets):
    lines = ["| Method | " + " | ".join(DATASET_NAME[d] for d in datasets) + " |",
             "|---|" + "---|" * len(datasets)]
    for n in names:
        row = []
        for d in datasets:
            c = table.get((n, d))
            if c is None or c["cost"]["time_s"] is None:
                row.append(fmt_cell(c) if c else "--")
                continue
            k = c["cost"]
            txt = f"{k['time_s']:.0f} s, {k['peak_ram_gb']:.1f} GB"
            if (k.get("peak_gpu_gb") or 0) >= 0.05:   # below: an idle device, not use
                txt += f", GPU {k['peak_gpu_gb']:.1f} GB"
            if k.get("shared_node"):
                txt += f" (shared {k['shared_node']:.0%})"
            row.append(txt)
        lines.append(f"| {n} | " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- LaTeX
# The paper's tables (tables.tex), from the same cells as tables.md. Needs
# booktabs and adjustbox. No cell is set in bold: the rank tests find no ranking
# (PROTOCOL.md), and a bold best-per-column would state one.

LATEX_SHORT = {"oot": "OOT", "oom_gpu": "OOM-G", "oom_host": "OOM-H",
               "verify": "ver.", "failed": "fail"}
LATEX_KEY = (r"Mean $\pm$ standard deviation over the seeds that gave a verified score; "
             r"\dag{} one score vector at every seed; a superscript $n/5$ gives the seeds scored "
             r"when fewer than five did; OOT out of time (4\,h); OOM-G and OOM-H out of GPU and "
             r"host memory; ver.\ failed verification; -- not run (outside the method's declared "
             r"datasets).")
NOT_RANKED_WHY = {"DiffGAD (test-selected)": "selects what it publishes by the test labels",
                  "GeneralDyG (test-selected)": "selects its checkpoint, and when to stop, by the test labels",
                  "GADY (test-selected)": "selects its checkpoint, and when to stop, by the test labels",
                  "RARE (structural only)": "is evaluated against the structural anomalies only"}

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}"}


def tex(s):
    """Text for a LaTeX cell, with every special character escaped."""
    return "".join(_TEX_SPECIAL.get(c, c) for c in str(s))


def _three(x):
    """Three decimals, the leading zero dropped below 1 (.421)."""
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


def latex_cell(cell, metric="auc_roc"):
    if cell is None:
        return "--"
    s = cell.get(metric)
    if s is None:
        return LATEX_SHORT[unscored_status(cell)]
    txt, marks = _three(s["mean"]), []
    if cell["deterministic"]:
        marks.append(r"\dag")
    elif s["sd"] is not None:
        txt += r"\,{\scriptsize$\pm$" + _three(s["sd"]) + "}"
    if cell["scored"] < cell["seeds"]:
        marks.append(f"{cell['scored']}/{cell['seeds']}")
    if marks:
        txt += r"\textsuperscript{" + ",".join(marks) + "}"
    return txt


def latex_rows(table, blocks, columns):
    """One row per name; `blocks` of names are separated by a rule; `columns` are (dataset, metric)."""
    out = []
    for i, names in enumerate([b for b in blocks if b]):
        if i:
            out.append(r"\midrule")
        out += [tex(n) + " & " + " & ".join(latex_cell(table.get((n, d)), m) for d, m in columns)
                + r" \\" for n in names]
    return out


def latex_table(head, rows, n_cols, caption, label):
    return "\n".join([r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      # Shrunk only when wider than the line: eight datasets with a
                      # standard deviation each do not fit at full size.
                      r"\begin{adjustbox}{max width=\linewidth}",
                      rf"\begin{{tabular}}{{l{'c' * n_cols}}}", r"\toprule", *head, r"\midrule",
                      *rows, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}"])


def not_ranked_sentence(names):
    shown = [n for n in NOT_RANKED if n in names]
    if not shown:
        return ""
    return (" Shown but not ranked (second block): "
            + "; ".join(f"{tex(n)}, which {NOT_RANKED_WHY[n]}" for n in shown) + ".")


def latex_static(table, names, datasets, metric, title, label):
    detectors, references = split_reference(names)
    blocks = [detectors, [n for n in NOT_RANKED if n in names], references]
    groups = by_regime(datasets)
    datasets = [d for _, ds in groups for d in ds]
    starts = [2 + sum(len(ds) for _, ds in groups[:i]) for i in range(len(groups))]
    head = [" & " + " & ".join(rf"\multicolumn{{{len(ds)}}}{{c}}{{{REGIME_TEXT[r].capitalize()}}}"
                               for r, ds in groups) + r" \\",
            "".join(rf"\cmidrule(lr){{{a}-{a + len(ds) - 1}}}" for a, (_, ds) in zip(starts, groups)),
            "Method & " + " & ".join(tex(DATASET_NAME[d]) for d in datasets) + r" \\"]
    caption = (f"Static node anomaly detection, {title} over seeds 0--4, the graphs grouped by "
               "anomaly regime: organic, the labels the data came with, or injected by BOND. " + LATEX_KEY
               + not_ranked_sentence(names)
               + (" The last block holds the reference detectors." if references else ""))
    return latex_table(head, latex_rows(table, blocks, [(d, metric) for d in datasets]),
                       len(datasets), caption, label)


def latex_streams(table, edge_names, graph_names, datasets, label):
    metrics = (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"))
    head = [" & " + " & ".join(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{tex(DATASET_NAME[d])}}}"
                              for d in datasets) + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + i * len(metrics)}-{1 + (i + 1) * len(metrics)}}}"
                    for i in range(len(datasets))),
            "Method & " + " & ".join(t for _ in datasets for _, t in metrics) + r" \\"]
    columns = [(d, m) for d in datasets for m, _ in metrics]
    caption = (f"Anomaly detection on edge streams ({one_regime(datasets)}: labelled attacks), over "
               "seeds 0--4. The first block scores edges, "
               "the second scores time windows. " + LATEX_KEY)
    return latex_table(head, latex_rows(table, [edge_names, graph_names], columns),
                       len(columns), caption, label)


def p_tex(p):
    """A p-value for LaTeX math: two decimals, or mantissa times a power of ten below 0.01
    (two decimals printed 6.1e-6 as 0.00)."""
    if p >= 0.01:
        return f"{p:.2f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"{mantissa}\cdot10^{{{int(exponent)}}}"


def latex_track(table, names, metric, title, label):
    """The snapshot track: one column group per graph, its three injection rates under it."""
    rates = ("01", "05", "10")
    head = [" & " + " & ".join(rf"\multicolumn{{{len(rates)}}}{{c}}{{{tex(g)}}}" for _, g in TRACK_GRAPHS)
            + r" \\",
            "".join(rf"\cmidrule(lr){{{2 + i * len(rates)}-{1 + (i + 1) * len(rates)}}}"
                    for i in range(len(TRACK_GRAPHS))),
            "Method & " + " & ".join(rf"{int(r)}\%" for _ in TRACK_GRAPHS for r in rates) + r" \\"]
    caption = (f"Snapshot track, {title} over seeds 0--4: one copy of each graph, the first half of its "
               r"snapshots for training and the second half scored, with injected anomalies numbering 1, 5 "
               r"and 10\% of the normal test edges. A run counts only if it publishes exactly the test "
               "edges. " + LATEX_KEY)
    return latex_table(head, latex_rows(table, [names], [(d, metric) for d in TRACK]),
                       len(TRACK), caption, label)


def latex_track_organic(table, names, metric, title, label):
    """The snapshot track's organic regime: one column per graph."""
    head = ["Method & " + " & ".join(tex(DATASET_NAME[d]) for d in TRACK_ORGANIC) + r" \\"]
    caption = (f"Snapshot track, organic regime, {title} over seeds 0--4: JODIE's graphs with every "
               "interaction kept and the labels they came with, read only by methods that take "
               "repeated pairs, the first 7 of its 14 snapshots for training and the other 7 scored. "
               "A run counts only if it publishes exactly the test interactions. " + LATEX_KEY)
    return latex_table(head, latex_rows(table, [names], [(d, metric) for d in TRACK_ORGANIC]),
                       len(TRACK_ORGANIC), caption, label)


def latex_cost_cell(cell):
    """Running time (s) / peak RAM (GB) [/ peak GPU (GB)], or why there is none."""
    if cell is None:
        return "--"
    k = cell["cost"]
    if k["time_s"] is None:
        return LATEX_SHORT.get(unscored_status(cell), "--")
    txt = rf"{k['time_s']:.0f}\,/\,{k['peak_ram_gb']:.1f}"
    if (k.get("peak_gpu_gb") or 0) >= 0.05:   # below: an idle device, not use
        txt += rf"\,/\,{k['peak_gpu_gb']:.1f}"
    if k.get("shared_node"):
        txt += r"\textsuperscript{s}"
    return txt


def latex_cost(table, names, datasets, head, caption, label):
    rows = [tex(n) + " & " + " & ".join(latex_cost_cell(table.get((n, d))) for d in datasets) + r" \\"
            for n in names]
    caption += (" Each cell: running time in seconds / peak RAM in GB / peak GPU memory in GB (absent "
                "when the run used no GPU), the median over the scored seeds, from the runner's monitor; "
                r"\textsuperscript{s} another run shared the node for part of it.")
    return latex_table(head, rows, len(datasets), caption, label)


def latex_ranks(tests, coverage, detectors, n_datasets, label, subject="Static node detectors",
                unit="graphs"):
    """Coverage and the average AUROC rank in each block the rank test ran on."""
    keys = [k for k, t in tests.items() if t]
    head = [rf"Method & {unit.capitalize()} scored (of " + str(n_datasets) + ")"
            + "".join(f" & Rank, {len(tests[k]['datasets'])} {unit}" for k in keys) + r" \\"]
    rows = []
    for n in sorted(detectors, key=lambda n: (-coverage.get(n, 0), n)):
        ranks = [tests[k]["average_rank"].get(n) for k in keys]
        rows.append(tex(n) + f" & {coverage.get(n, 0)}"
                    + "".join(" & --" if r is None else f" & {r:.2f}" for r in ranks) + r" \\")
    def p_text(t):
        return "not computable" if t["friedman_p"] is None else f"$p = {p_tex(t['friedman_p'])}$"
    stats = "; ".join(f"over {len(tests[k]['datasets'])} {unit} and {tests[k]['methods']} methods, "
                      f"Friedman {p_text(tests[k])} and Nemenyi critical difference "
                      f"{tests[k]['nemenyi_cd']:.2f} at $\\alpha = {tests[k]['alpha']}$" for k in keys)
    rejected = [k for k in keys if tests[k]["friedman_p"] is not None
                and tests[k]["friedman_p"] < tests[k]["alpha"]]
    if not keys:
        verdict = ""
    elif rejected:
        verdict = ("The Friedman test rejects equal performance over "
                   + " and ".join(f"{len(tests[k]['datasets'])} {unit}" for k in rejected) + ".")
    else:
        verdict = "No test rejects equal performance, so the ranks order nothing."
    caption = (f"{subject}: {unit} with a verified AUROC, and the average AUROC rank "
               f"over the {unit} every ranked method scored (1 is best; -- not in that block). "
               + (stats[0].upper() + stats[1:] + ". " if stats else "") + verdict)
    return latex_table(head, rows, 1 + len(keys), caption, label)


def cd_diagram(test, path):
    """Demsar's critical-difference diagram."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    avg, cd, k = test["average_rank"], test["nemenyi_cd"], test["methods"]
    names = list(avg)
    half = (len(names) + 1) // 2
    rows = max(half, len(names) - half)
    fig, ax = plt.subplots(figsize=(9, 1.4 + 0.3 * rows))
    # Rank 1 (best) on the right, as in Demsar (2006); labels outside the axis.
    ax.set_xlim(k + 4.0, -3.0)
    ax.set_ylim(-(rows * 0.6 + 0.5), 1.4)
    ax.axis("off")
    ax.hlines(0, 1, k, color="black", lw=1)
    for i in range(1, k + 1):
        ax.vlines(i, 0, 0.15, color="black", lw=1)
        ax.text(i, 0.35, str(i), ha="center", fontsize=8)
    for j, n in enumerate(names):          # names are sorted best first
        r = avg[n]
        best_side = j < half
        y = -(j + 1) * 0.6 if best_side else -(len(names) - j) * 0.6
        end = 0.5 if best_side else k + 0.5
        ax.vlines(r, y, 0, color="black", lw=0.7)
        ax.hlines(y, r, end, color="black", lw=0.7)
        ax.text(end - 0.1 if best_side else end + 0.1, y, f"{n} ({r:.2f})", va="center",
                fontsize=8, ha="left" if best_side else "right")
    # Groups whose ranks lie within one CD: maximal runs, drawn as bars.
    ordered = sorted(names, key=lambda n: avg[n])
    groups, y = [], 0.9
    for i, a in enumerate(ordered):
        j = max(jj for jj in range(i, len(ordered)) if avg[ordered[jj]] - avg[a] <= cd)
        if j > i and not any(gi <= i and j <= gj for gi, gj in groups):
            groups.append((i, j))
    for gi, gj in groups:
        ax.hlines(-0.25 - 0.12 * groups.index((gi, gj)), avg[ordered[gi]] - 0.03,
                  avg[ordered[gj]] + 0.03, color="black", lw=2.5)
    ax.hlines(y, 1, 1 + cd, color="black", lw=1.5)
    ax.text(1 + cd / 2, y + 0.2, f"CD = {cd:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def load_rows(paths):
    rows = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        rows += data if isinstance(data, list) else list(data.values())
    return rows


def load_reasons(paths):
    reasons = {}
    for p in paths:
        if Path(p).is_file():
            for line in Path(p).read_text().splitlines():
                if "\t" in line:
                    k, v = line.split("\t", 1)
                    reasons[k] = v
    return reasons


def load_overrides(paths):
    """experiment -> failed-check count from re-verifications.

    A .json file is a re-verification summary (a list whose entries hold the
    report's lines under "verify"); a .jsonl file has one row per experiment
    with the report as a dict, as snapshot_track's recover.py writes it. A
    later row for the same experiment wins."""
    out = {}
    for path in [paths] if isinstance(paths, (str, Path)) else paths or []:
        if not (path and Path(path).is_file()):
            continue
        if str(path).endswith(".jsonl"):
            for line in Path(path).read_text().splitlines():
                e = json.loads(line) if line.strip() else {}
                if isinstance(e.get("verify"), dict):
                    out[e["experiment"]] = int(e["verify"]["failed"])
            continue
        for e in json.loads(Path(path).read_text()):
            for line in e.get("verify", []):
                m = re.search(r"(\d+) failed", line)
                if m:
                    out[e["experiment"]] = int(m.group(1))
    return out


def load_inert(paths):
    groups = []
    for p in paths:
        if Path(p).is_file():
            groups += [set(g["experiments"]) for g in json.loads(Path(p).read_text()).get("inert", [])]
    return groups


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collected", nargs="+", required=True, help="validation/collect.py outputs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reasons", nargs="*", default=[
        str(ROOT / "benchmark/phase_a/private/method-failures.txt"),
        str(ROOT / "benchmark/phase_a2/private/method-failures.txt")])
    ap.add_argument("--reverified", nargs="*",
                    default=[str(ROOT / "benchmark/rescore_markers/private/summary.json")],
                    help="re-verification summaries (.json) or recover.py rows (.jsonl)")
    ap.add_argument("--seed-check", nargs="*", default=[
        str(ROOT / "benchmark/seed_scan/private/phase-a-all.json")])
    ap.add_argument("--repeats", nargs="*", default=[
        str(ROOT / "benchmark/gpu_repeat/private/collected.json"),
        str(ROOT / "benchmark/rare_repeat/private/collected.json")],
        help="collect.py outputs of same-seed repeat campaigns (absent files are skipped)")
    ap.add_argument("--repeat-check", nargs="*", default=[
        str(ROOT / "benchmark/gpu_repeat/private/seed-check.json"),
        str(ROOT / "benchmark/rare_repeat/private/seed-check.json")],
        help="seed_check.py outputs over the same repeat runs")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "validation"))
    from clusterenv import assert_private

    rows = load_rows(args.collected)
    shared_fractions(rows)
    kinds, overrides = oom_kinds(rows), load_overrides(args.reverified)
    reasons, inert = load_reasons(args.reasons), load_inert(args.seed_check)
    chosen = choose(rows)
    main_t = cells(chosen, SEEDS, kinds, overrides, reasons, inert)
    cost_t = cells(chosen, (0,), kinds, overrides, reasons, inert)

    def names_for(datasets, table, keep=lambda n: True):
        return sorted({n for (n, d) in table if d in datasets and keep(n)})

    static_names = names_for(STATIC, main_t)
    edge_names = names_for(STREAMS, main_t, lambda n: n not in GRAPH_STREAM)
    graph_names = names_for(STREAMS, main_t, lambda n: n in GRAPH_STREAM)
    gen_names = names_for(GENERATED, cost_t)
    track_names = names_for(TRACK, main_t)

    # The CPU reruns of the GPU out-of-memory pairs, a supplementary table.
    cpu_rows = [dict(r, label="phase-a") for r in rows if r.get("label") == "a2-oom-cpu"]
    cpu_chosen, cpu_kinds = choose(cpu_rows), oom_kinds(cpu_rows)
    cpu_t = {k: v for k, v in cells(cpu_chosen, SEEDS, cpu_kinds, overrides, reasons, inert).items()
             if k[1] in STATIC}
    cpu_t.update({k: v for k, v in cells(cpu_chosen, (0,), cpu_kinds, overrides, reasons, inert).items()
                  if k[1] in GENERATED})
    cpu_names = names_for(STATIC + GENERATED, cpu_t)

    # The prime-bucket sensitivity runs (opt-prime-buckets): never in the main
    # cells (their label has no PRIORITY), shown beside upstream's setting.
    prime_rows = [dict(r, label="phase-a") for r in rows if r.get("label") == "prime-buckets"]
    prime_t = cells(choose(prime_rows), SEEDS, oom_kinds(prime_rows), overrides, reasons, inert)
    prime_names = sorted({n for n, _ in prime_t})

    # AnoGraph under patches/0003's universal hash family (opt-universal-hash),
    # beside upstream's hash. Neither these runs nor their controls (label
    # "universal-hash-control", the default family at seed 0) have a PRIORITY,
    # so neither fills a main cell.
    uni_rows = [dict(r, label="phase-a") for r in rows if r.get("label") == "universal-hash"]
    uni_t = cells(choose(uni_rows), SEEDS, oom_kinds(uni_rows), overrides, reasons, inert)
    uni_names = sorted({n for n, _ in uni_t})

    coverage = {n: sum(scored(main_t.get((n, d))) for d in STATIC) for n in static_names}
    detectors, references = split_reference(static_names)
    full = complete_block(main_t, detectors, STATIC)
    no_flickr = [d for d in STATIC if d != "bond_inj_flickr"]
    tests = {"all_8": rank_test(main_t, full, STATIC) if len(full) >= 3 else None}
    block7 = complete_block(main_t, detectors, no_flickr)
    tests["without_flickr"] = rank_test(main_t, block7, no_flickr) if len(block7) >= 3 else None
    # Within each regime (opt-regimes, added 2026-12-10 after these results were
    # known): beside the protocol's tests over both, never instead of them.
    regime_tests = {}
    for regime, ds in by_regime(STATIC):
        block = complete_block(main_t, detectors, ds)
        regime_tests[regime] = rank_test(main_t, block, ds) if len(block) >= 3 and len(ds) >= 2 else None

    # The snapshot track ranks over the datasets every compared method scored:
    # first the methods that scored all 12, then every method that scored any
    # over the datasets all of those scored (GeneralDyG's and GADY's upstream
    # code take some graphs only), each with its coverage beside it. A method
    # that scored none is in the coverage table, not in a test, so it cannot
    # empty the shared set; a NOT_RANKED configuration is shown, not ranked.
    track_cov = {n: sum(scored(main_t.get((n, d))) for d in TRACK) for n in track_names}
    track_ranked = [n for n in split_reference(track_names)[0] if track_cov[n]]
    track_full = complete_block(main_t, track_ranked, TRACK)
    track_shared = [d for d in TRACK if all(scored(main_t.get((n, d))) for n in track_ranked)]
    track_tests = {"all_12": rank_test(main_t, track_full, TRACK) if len(track_full) >= 3 else None}
    if len(track_full) < len(track_ranked) and len(track_ranked) >= 3 and len(track_shared) >= 2:
        track_tests["shared"] = rank_test(main_t, track_ranked, track_shared)
    # The track's organic regime, ranked on its own by the same rule (campaign 3,
    # make_jobs.py): only the methods that read repeated pairs run on it.
    org_names = names_for(TRACK_ORGANIC, main_t)
    org_cov = {n: sum(scored(main_t.get((n, d))) for d in TRACK_ORGANIC) for n in org_names}
    org_ranked = [n for n in split_reference(org_names)[0] if org_cov[n]]
    org_full = complete_block(main_t, org_ranked, TRACK_ORGANIC)
    org_shared = [d for d in TRACK_ORGANIC if all(scored(main_t.get((n, d))) for n in org_ranked)]
    org_tests = {"all_3": rank_test(main_t, org_full, TRACK_ORGANIC) if len(org_full) >= 3 else None}
    if len(org_full) < len(org_ranked) and len(org_ranked) >= 3 and len(org_shared) >= 2:
        org_tests["shared"] = rank_test(main_t, org_ranked, org_shared)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Benchmark tables", "",
          "Generated by `benchmark/tables.py` from the campaign records; do not edit.",
          "Cells: mean +- sd over the seeds that gave a verified score; `(det.)` one score",
          "vector at every seed; `[n/5]` seeds scored; OOT out of time (4 h), OOM-GPU / OOM-host",
          "out of memory (15 GB GPU slice / 98 GB RAM), verify failed verification;",
          "`--` not run: the dataset is outside the method's declared datasets. Cost cells:",
          "running time, peak RAM, peak GPU memory, and `(shared x%)` when another run",
          "used the node for that part of this one.", ""]
    for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"), ("recall_at_k", "Recall@k")):
        for regime, ds in by_regime(STATIC):
            md += [f"## Static node, {REGIME_TEXT[regime]}, {title}", "", markdown(main_t, static_names, ds, metric), ""]
    for regime, ds in by_regime(STATIC):
        md += [f"## Static node, {REGIME_TEXT[regime]}, samples scored (anomalies among them)", "",
               samples_markdown(main_t, static_names, ds), ""]
    md += ["## Coverage (static node, datasets scored of 8)", "",
           "| Method | Scored |", "|---|---|"] + [f"| {n} | {c} |" for n, c in sorted(coverage.items(), key=lambda kv: -kv[1])] + [""]
    for key, t in tests.items():
        if t:
            md += [f"## Ranks, static node AUROC, both regimes ({key}: {len(t['datasets'])} datasets, {t['methods']} methods)", "",
                   "Over organic and injected graphs together, as PROTOCOL.md fixed in advance.",
                   f"Friedman p = {t['friedman_p']:.3g}; Nemenyi CD = {t['nemenyi_cd']:.2f} at alpha {t['alpha']}.", "",
                   "| Method | Average rank |", "|---|---|"] + [f"| {n} | {r:.2f} |" for n, r in t["average_rank"].items()] + [""]
            cd_diagram(t, out / f"cd-static-{key}.png")
    for regime, t in regime_tests.items():
        if t:
            p_text = "not computable" if t["friedman_p"] is None else f"{t['friedman_p']:.3g}"
            md += [f"## Ranks, static node AUROC, {REGIME_TEXT[regime]} ({len(t['datasets'])} datasets, {t['methods']} methods)", "",
                   "Within one regime: added 2026-12-10, after these results were known, beside the",
                   "ranks over both regimes, not instead of them.",
                   f"Friedman p = {p_text}; Nemenyi CD = {t['nemenyi_cd']:.2f} at alpha {t['alpha']}.", "",
                   "| Method | Average rank |", "|---|---|"] + [f"| {n} | {r:.2f} |" for n, r in t["average_rank"].items()] + [""]
            cd_diagram(t, out / f"cd-static-{regime}.png")
    vs = versus_reference(main_t, detectors, references, STATIC)
    reps = repeat_rows(load_rows([p for p in args.repeats if Path(p).is_file()]),
                       [json.loads(Path(p).read_text()) for p in args.repeat_check if Path(p).is_file()],
                       main_t, overrides, reasons)
    if references:
        md += ["## Static node AUROC against the reference detectors", "",
               "Over the graphs both scored: wins/ties/losses on the mean (ties equal to three",
               "decimals) and the two-sided exact Wilcoxon signed-rank p, uncorrected", "(PROTOCOL.md).", "",
               versus_markdown(vs, detectors, references), ""]
    if reps:
        md += ["## Same-seed repeats", "",
               "Runs of one configuration at one seed, each alone on its node. By the rule",
               "fixed before the runs (PROTOCOL.md): one score vector, the seed fixes the run;",
               "several whose AUROC agrees to 4 decimals, floating-point noise; otherwise the",
               "repeat range is reported beside the seed sd over seeds 0-4.", "",
               repeats_markdown(reps), ""]
    for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC")):
        md += [f"## Edge stream, {one_regime(STREAMS)}, {title}", "", markdown(main_t, edge_names, STREAMS, metric), "",
               f"## Graph stream (time windows), {one_regime(STREAMS)}, {title}", "",
               markdown(main_t, graph_names, STREAMS, metric), ""]
    md += [f"## Streams, {one_regime(STREAMS)}, samples scored (anomalies among them)", "",
           "F-FADE scores the stream after its setup prefix; the graph-stream variants score",
           "time windows, not edges. SedanSpot scores every edge, its first 10,000 as 0 while",
           "its sample fills. Where seeds differ, each count is listed.", "",
           samples_markdown(main_t, edge_names + graph_names, STREAMS), ""]
    if track_names:
        md += ["## Snapshot track", "",
               "One copy of each graph, the first half of its snapshots for training and the",
               "test half scored, anomalies injected at 1, 5 and 10% (datasets/SNAPSHOT_TRACK.md).",
               "A run counts only if it publishes exactly the test part and the evaluator scores",
               "all of it (benchmark/snapshot_track/make_jobs.py); otherwise `verify`.", ""]
        for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"), ("recall_at_k", "Recall@k")):
            md += [f"## Snapshot track, {one_regime(TRACK)}, {title}", "", markdown(main_t, track_names, TRACK, metric), ""]
        md += [f"## Snapshot track, {one_regime(TRACK)}, samples scored (anomalies among them)", "",
               samples_markdown(main_t, track_names, TRACK), "",
               "## Coverage (snapshot track, datasets scored of 12)", "",
               "| Method | Scored |", "|---|---|"] + [
               f"| {n} | {c} |" for n, c in sorted(track_cov.items(), key=lambda kv: (-kv[1], kv[0]))] + [""]
        for key, t in track_tests.items():
            if t:
                p_text = "not computable" if t["friedman_p"] is None else f"{t['friedman_p']:.3g}"
                md += [f"## Ranks, snapshot track AUROC ({key}: {len(t['datasets'])} datasets, {t['methods']} methods)", "",
                       f"Friedman p = {p_text}; Nemenyi CD = {t['nemenyi_cd']:.2f} at alpha {t['alpha']}.", "",
                       "| Method | Average rank |", "|---|---|"] + [f"| {n} | {r:.2f} |" for n, r in t["average_rank"].items()] + [""]
                cd_diagram(t, out / f"cd-track-{key}.png")
        md += ["## Cost, snapshot track (median over scored seeds)", "",
               cost_markdown(main_t, track_names, TRACK), ""]
    if org_names:
        md += ["## Snapshot track, organic regime", "",
               "JODIE's Wikipedia, MOOC and Reddit with every interaction kept and the labels they",
               "came with (datasets/SNAPSHOT_TRACK.md). Only methods that take repeated pairs read",
               "them, so they are ranked on their own, never with the injected regime.", ""]
        for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"), ("recall_at_k", "Recall@k")):
            md += [f"## Snapshot track, {one_regime(TRACK_ORGANIC)}, {title}", "",
                   markdown(main_t, org_names, TRACK_ORGANIC, metric), ""]
        md += [f"## Snapshot track, {one_regime(TRACK_ORGANIC)}, samples scored (labelled among them)", "",
               samples_markdown(main_t, org_names, TRACK_ORGANIC), "",
               f"## Coverage (snapshot track, organic regime, datasets scored of {len(TRACK_ORGANIC)})", "",
               "| Method | Scored |", "|---|---|"] + [
               f"| {n} | {c} |" for n, c in sorted(org_cov.items(), key=lambda kv: (-kv[1], kv[0]))] + [""]
        for key, t in org_tests.items():
            if t:
                p_text = "not computable" if t["friedman_p"] is None else f"{t['friedman_p']:.3g}"
                md += [f"## Ranks, snapshot track organic regime AUROC ({key}: {len(t['datasets'])} datasets, "
                       f"{t['methods']} methods)", "",
                       f"Friedman p = {p_text}; Nemenyi CD = {t['nemenyi_cd']:.2f} at alpha {t['alpha']}.", "",
                       "| Method | Average rank |", "|---|---|"] + [f"| {n} | {r:.2f} |" for n, r in t["average_rank"].items()] + [""]
                cd_diagram(t, out / f"cd-track-organic-{key}.png")
        md += ["## Cost, snapshot track, organic regime (median over scored seeds)", "",
               cost_markdown(main_t, org_names, TRACK_ORGANIC), ""]
    md += ["## Cost, static node (median over scored seeds)", "", cost_markdown(main_t, static_names, STATIC), "",
           "## Cost, generated graphs (seed 0)", "", cost_markdown(cost_t, gen_names, GENERATED), "",
           "## Cost, streams (median over scored seeds)", "", cost_markdown(main_t, edge_names + graph_names, STREAMS), "",
           "## Supplementary: GPU out-of-memory pairs rerun on the CPU", "",
           markdown(cpu_t, cpu_names, [d for d in STATIC + GENERATED if any((n, d) in cpu_t for n in cpu_names)], "auc_roc"), ""]
    if prime_t:
        md += ["## Supplementary: AnoGraph and MIDAS with a prime number of buckets", "",
               "Upstream's setting beside the prime one, seeds 0-4. At 1021 columns MIDAS's hash",
               "draws a different split of the ids per seed (its 32-bit products wrap, and 2^32",
               "is a multiple of 1024 but not of 1021); at 31 buckets AnoGraph splits them by id",
               "mod 31 at every seed, so its seed changes almost nothing (methods/*/README.md).", "",
               beside_markdown(main_t, prime_t, prime_names, STREAMS, "prime"), ""]
    if uni_t:
        md += ["## Supplementary: AnoGraph with a hash that draws a split per seed", "",
               "Upstream's hash beside ((a*x + b) mod (2^31 - 1)) mod 32 (patches/0003, not",
               "upstream's method), seeds 0-4. Upstream's hash splits node ids by their value",
               "mod 32, or a coarser power of two, at every seed (methods/anograph/README.md).", "",
               beside_markdown(main_t, uni_t, uni_names, STREAMS, "universal"), ""]
    text = "\n".join(md)
    latex = "\n\n".join(
        ["% Generated by benchmark/tables.py from the campaign records; do not edit.\n"
         "% Needs \\usepackage{booktabs} and \\usepackage{adjustbox}."]
        + [latex_static(main_t, static_names, STATIC, metric, title, f"tab:static-{metric.replace('_', '-')}")
           for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"))]
        + [latex_streams(main_t, edge_names, graph_names, STREAMS, "tab:streams"),
           latex_ranks(tests, coverage, detectors, len(STATIC), "tab:static-ranks")]
        + ([latex_track(main_t, track_names, metric, title, f"tab:track-{metric.replace('_', '-')}")
            for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"))]
           + [latex_ranks(track_tests, track_cov, track_ranked, len(TRACK), "tab:track-ranks",
                          subject="Snapshot-track detectors", unit="datasets")]
           if track_names else [])
        + ([latex_track_organic(main_t, org_names, metric, title, f"tab:track-organic-{metric.replace('_', '-')}")
            for metric, title in (("auc_roc", "AUROC"), ("auc_pr", "AUPRC"))]
           + [latex_ranks(org_tests, org_cov, org_ranked, len(TRACK_ORGANIC), "tab:track-organic-ranks",
                          subject="Snapshot-track detectors, organic regime", unit="datasets")]
           if org_names else [])
        + [latex_cost(main_t, static_names, [d for _, ds in by_regime(STATIC) for d in ds],
                      ["Method & " + " & ".join(tex(DATASET_NAME[d]) for _, ds in by_regime(STATIC)
                                                for d in ds) + r" \\"],
                      "Cost, static node anomaly detection.", "tab:cost-static")]
        + ([latex_cost(main_t, track_names, TRACK,
                       [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{tex(g)}}}" for _, g in TRACK_GRAPHS)
                        + r" \\",
                        "".join(rf"\cmidrule(lr){{{2 + i * 3}-{4 + i * 3}}}" for i in range(len(TRACK_GRAPHS))),
                        "Method & " + " & ".join(rf"{int(r)}\%" for _ in TRACK_GRAPHS
                                                 for r in ("01", "05", "10")) + r" \\"],
                       "Cost, snapshot track.", "tab:cost-track")] if track_names else [])
        + ([latex_cost(main_t, org_names, TRACK_ORGANIC,
                       ["Method & " + " & ".join(tex(DATASET_NAME[d]) for d in TRACK_ORGANIC) + r" \\"],
                       "Cost, snapshot track, organic regime.", "tab:cost-track-organic")] if org_names else [])
        + [latex_cost(main_t, edge_names + graph_names, STREAMS,
                      ["Method & " + " & ".join(tex(DATASET_NAME[d]) for d in STREAMS) + r" \\"],
                      "Cost, streams.", "tab:cost-streams")]) + "\n"
    blob = json.dumps({"static": {f"{n}|{d}": c for (n, d), c in main_t.items()},
                       "cost_generated": {f"{n}|{d}": c for (n, d), c in cost_t.items() if d in GENERATED},
                       "cpu_supplement": {f"{n}|{d}": c for (n, d), c in cpu_t.items()},
                       "coverage": coverage, "rank_tests": tests, "versus_reference": vs,
                       "regime": REGIME, "regime_rank_tests": regime_tests,
                       "repeats": reps,
                       "track": {f"{n}|{d}": c for (n, d), c in main_t.items() if d in TRACK},
                       "track_coverage": track_cov, "track_rank_tests": track_tests,
                       "track_organic": {f"{n}|{d}": c for (n, d), c in main_t.items() if d in TRACK_ORGANIC},
                       "track_organic_coverage": org_cov, "track_organic_rank_tests": org_tests,
                       "prime_buckets": {f"{n}|{d}": c for (n, d), c in prime_t.items()},
                       "universal_hash": {f"{n}|{d}": c for (n, d), c in uni_t.items()}},
                      indent=1, sort_keys=True)
    for name, content in (("tables.md", text), ("tables.json", blob), ("tables.tex", latex)):
        assert_private(content, name)
        (out / name).write_text(content + "\n")
    print(f"[OK] {len(main_t)} cells, {len(cost_t)} cost cells -> {out}")
    for key, t in tests.items():
        if t:
            print(f"[INFO] ranks {key}: {t['methods']} methods x {len(t['datasets'])} datasets, "
                  f"Friedman p {t['friedman_p']:.3g}, CD {t['nemenyi_cd']:.2f}")
    for regime, t in regime_tests.items():
        if t:
            p_text = "n/a" if t["friedman_p"] is None else f"{t['friedman_p']:.3g}"
            print(f"[INFO] ranks {regime}: {t['methods']} methods x {len(t['datasets'])} datasets, "
                  f"Friedman p {p_text}, CD {t['nemenyi_cd']:.2f}")
    for key, t in track_tests.items():
        if t:
            p_text = "n/a" if t["friedman_p"] is None else f"{t['friedman_p']:.3g}"
            print(f"[INFO] track ranks {key}: {t['methods']} methods x {len(t['datasets'])} datasets, "
                  f"Friedman p {p_text}, CD {t['nemenyi_cd']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
