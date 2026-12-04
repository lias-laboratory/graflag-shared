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

DATASET_NAME = {
    "bond_books": "Books", "bond_disney": "Disney", "bond_enron": "Enron",
    "bond_reddit": "Reddit", "bond_weibo": "Weibo", "bond_inj_cora": "Cora",
    "bond_inj_amazon": "Amazon", "bond_inj_flickr": "Flickr",
    "bond_gen_100": "gen_100", "bond_gen_500": "gen_500", "bond_gen_1000": "gen_1000",
    "bond_gen_5000": "gen_5000", "bond_gen_10000": "gen_10000", "bond_gen_time": "gen_time",
    "anograph_darpa": "DARPA", "anograph_iscx": "ISCX",
}

BOND_NAME = {
    "adone": "AdONE", "anomalous": "ANOMALOUS", "anomalydae": "AnomalyDAE",
    "card": "CARD", "cola": "CoLA", "conad": "CoNAD", "dmgd": "DMGD",
    "dominant": "DOMINANT", "done": "DONE", "gaan": "GAAN", "gadnr": "GAD-NR",
    "gae": "GAE", "guide": "GUIDE", "ocgnn": "OCGNN", "one": "ONE",
    "radar": "Radar", "scan": "SCAN",
}
OTHER_NAME = {"ada_gad": "ADA-GAD", "diffgad": "DiffGAD", "rare": "RARE",
              "huge_gad": "HUGE-GAD", "f_fade": "F-FADE"}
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
NOT_RANKED = ("DiffGAD (test-selected)", "RARE (structural only)")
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


def choose(rows):
    """{(config_key, seed): row}, the highest-priority run of each seed."""
    best = {}
    for r in rows:
        prio = PRIORITY.get(r.get("label"))
        if prio is None or "SEED" not in (r.get("params") or {}):
            continue
        key = (config_key(r), r["params"]["SEED"])
        if key not in best or prio > PRIORITY[best[key]["label"]]:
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


def outcome(row, kinds, overrides, reasons):
    """(status, detail): status is 'ok' (detail: metrics) or a STATUS_TEXT key."""
    if row.get("skipped"):
        reason = row.get("skip_reason")
        status = {"timeout": "oot", "gpu_memory": "oom_gpu",
                  "host_memory": "oom_host"}.get(reason, "failed")
        return status, f"skipped: {row['skipped']}"
    st = row.get("status")
    if st == "completed":
        if verify_failed(row, overrides):
            return "verify", reasons.get(pair(row)) or failed_check(row)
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

def fmt_cell(cell, metric="auc_roc"):
    if cell is None:
        return "--"
    s = cell.get(metric)
    if s is None:
        sts = {v["status"] for v in cell["not_scored"].values()}
        st = "verify" if "verify" in sts else sorted(sts)[0] if sts else "failed"
        return SHORT[st]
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


def load_overrides(path):
    """experiment -> failed-check count from a re-verification summary."""
    out = {}
    if path and Path(path).is_file():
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
    ap.add_argument("--reverified", default=str(ROOT / "benchmark/rescore_markers/private/summary.json"))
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

    coverage = {n: sum(scored(main_t.get((n, d))) for d in STATIC) for n in static_names}
    detectors, references = split_reference(static_names)
    full = complete_block(main_t, detectors, STATIC)
    no_flickr = [d for d in STATIC if d != "bond_inj_flickr"]
    tests = {"all_8": rank_test(main_t, full, STATIC) if len(full) >= 3 else None}
    block7 = complete_block(main_t, detectors, no_flickr)
    tests["without_flickr"] = rank_test(main_t, block7, no_flickr) if len(block7) >= 3 else None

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
        md += [f"## Static node, {title}", "", markdown(main_t, static_names, STATIC, metric), ""]
    md += ["## Static node, samples scored (anomalies among them)", "",
           samples_markdown(main_t, static_names, STATIC), ""]
    md += ["## Coverage (static node, datasets scored of 8)", "",
           "| Method | Scored |", "|---|---|"] + [f"| {n} | {c} |" for n, c in sorted(coverage.items(), key=lambda kv: -kv[1])] + [""]
    for key, t in tests.items():
        if t:
            md += [f"## Ranks, static node AUROC ({key}: {len(t['datasets'])} datasets, {t['methods']} methods)", "",
                   f"Friedman p = {t['friedman_p']:.3g}; Nemenyi CD = {t['nemenyi_cd']:.2f} at alpha {t['alpha']}.", "",
                   "| Method | Average rank |", "|---|---|"] + [f"| {n} | {r:.2f} |" for n, r in t["average_rank"].items()] + [""]
            cd_diagram(t, out / f"cd-static-{key}.png")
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
        md += [f"## Edge stream, {title}", "", markdown(main_t, edge_names, STREAMS, metric), "",
               f"## Graph stream (time windows), {title}", "", markdown(main_t, graph_names, STREAMS, metric), ""]
    md += ["## Streams, samples scored (anomalies among them)", "",
           "F-FADE scores the stream after its setup prefix; the graph-stream variants score",
           "time windows, not edges. Where seeds differ, each count is listed.", "",
           samples_markdown(main_t, edge_names + graph_names, STREAMS), ""]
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
    text = "\n".join(md)
    blob = json.dumps({"static": {f"{n}|{d}": c for (n, d), c in main_t.items()},
                       "cost_generated": {f"{n}|{d}": c for (n, d), c in cost_t.items() if d in GENERATED},
                       "cpu_supplement": {f"{n}|{d}": c for (n, d), c in cpu_t.items()},
                       "coverage": coverage, "rank_tests": tests, "versus_reference": vs,
                       "repeats": reps,
                       "prime_buckets": {f"{n}|{d}": c for (n, d), c in prime_t.items()}},
                      indent=1, sort_keys=True)
    for name, content in (("tables.md", text), ("tables.json", blob)):
        assert_private(content, name)
        (out / name).write_text(content + "\n")
    print(f"[OK] {len(main_t)} cells, {len(cost_t)} cost cells -> {out}")
    for key, t in tests.items():
        if t:
            print(f"[INFO] ranks {key}: {t['methods']} methods x {len(t['datasets'])} datasets, "
                  f"Friedman p {t['friedman_p']:.3g}, CD {t['nemenyi_cd']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
