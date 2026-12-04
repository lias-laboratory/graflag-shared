#!/usr/bin/env python3
"""RARE with all anomalies against RARE with structural anomalies, seed by seed.

    python3 benchmark/rare_labels/compare.py \
        --structural benchmark/tables/private/collected-all.json \
        --full benchmark/rare_labels/private/collected.json \
        --results benchmark/rare_labels/private/results \
        [--config ~/.config/graflag/<cluster>.env] --out-dir benchmark/rare_labels/private

RARE's `_TASK` picks the positives its own evaluation uses; read from the
code, it does not reach the scores (methods/rare/README.md). Each seed was
run once per task, so this reads both runs' published scores against the
same two label sets: the structural bit only, and any non-zero `y`. If the
task did not reach the scores, the two runs at a seed differ by RARE's GPU
run-to-run variation alone, and neither run flags more of the anomalies only
the full labels count (contextual ones on BOND's graphs).

Completed runs are read from RESULTS/<experiment>.json; with --config a
missing copy is fetched from the share first. Writes rare-labels-compare.md
and .json to --out-dir.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

STRUCTURAL, FULL = "structural", "full"


def task_of(row):
    return FULL if (row.get("params") or {}).get("TASK") == "all-anomaly" else STRUCTURAL


def one_run(scores, structural, full):
    """What one run's published scores flag, and its AUROC against each label set."""
    scores = np.asarray(scores, dtype=float)
    structural = np.asarray(structural, dtype=int)
    full = np.asarray(full, dtype=int)
    if not (scores.shape == structural.shape == full.shape):
        raise ValueError(f"lengths differ: {scores.shape}, {structural.shape}, {full.shape}")
    if (structural > full).any():
        raise ValueError("a structural anomaly is missing from the full labels")
    flagged = scores > 0         # RARE scores only verified anchors; every other node is 0
    other = (full == 1) & (structural == 0)
    return {"flagged": int(flagged.sum()),
            "flagged_structural": int((flagged & (structural == 1)).sum()),
            "flagged_other_anomaly": int((flagged & other).sum()),
            "flagged_normal": int((flagged & (full == 0)).sum()),
            "distinct_scores": int(np.unique(scores).size),
            "auroc_structural": float(roc_auc_score(structural, scores)),
            "auroc_full": float(roc_auc_score(full, scores))}


def summarise(per_seed):
    """per_seed: {seed: {task: run dict or None}} -> the facts a reader needs."""
    diffs = {s: abs(t[FULL]["auroc_structural"] - t[STRUCTURAL]["auroc_structural"])
             for s, t in per_seed.items() if t.get(FULL) and t.get(STRUCTURAL)}
    refused = {task: sorted(s for s, t in per_seed.items() if t.get(task) is None)
               for task in (STRUCTURAL, FULL)}
    structural_aurocs = [t[STRUCTURAL]["auroc_structural"] for t in per_seed.values() if t.get(STRUCTURAL)]
    return {"seeds_with_both": sorted(diffs),
            "largest_difference": max(diffs.values()) if diffs else None,
            "at_seed": max(diffs, key=diffs.get) if diffs else None,
            "seed_sd_structural": statistics.stdev(structural_aurocs) if len(structural_aurocs) > 1 else None,
            "not_completed": refused,
            "same_seeds_completed": refused[STRUCTURAL] == refused[FULL],
            "most_other_anomalies_flagged": max((r["flagged_other_anomaly"] for t in per_seed.values()
                                                 for r in t.values() if r), default=None)}


def fetch(experiments, results, config):
    from graflag.core import GraFlag
    from graflag.ssh import remote_path
    g = GraFlag(config_file=config, interactive=False)
    for e in experiments:
        out = results / f"{e}.json"
        if out.exists():
            continue
        cp = g.ssh.execute(f"cat {remote_path(g.config.remote_shared_dir, 'experiments', e, 'results.json')}")
        if cp.returncode != 0:
            raise RuntimeError(f"could not read {e}/results.json (exit {cp.returncode})")
        json.loads(cp.stdout)
        out.write_text(cp.stdout)


def markdown(report):
    lines = ["| Dataset | Seed | Task | Flagged | of them structural | other anomalies | normal "
             "| AUROC, structural labels | AUROC, all labels |", "|---" * 9 + "|"]
    for ds, seeds in report["datasets"].items():
        for seed, tasks in seeds["per_seed"].items():
            for task in (STRUCTURAL, FULL):
                r = tasks.get(task)
                if r is None:
                    lines.append(f"| {ds} | {seed} | {task} | refused | | | | | |")
                else:
                    lines.append(f"| {ds} | {seed} | {task} | {r['flagged']} | {r['flagged_structural']} "
                                 f"| {r['flagged_other_anomaly']} | {r['flagged_normal']} "
                                 f"| {r['auroc_structural']:.4f} | {r['auroc_full']:.4f} |")
    lines += ["", "| Dataset | Same seeds completed | Largest difference, structural labels (seed) "
              "| Seed sd, structural-only runs |", "|---|---|---|---|"]
    for ds, seeds in report["datasets"].items():
        s = seeds["summary"]
        diff = "--" if s["largest_difference"] is None else f"{s['largest_difference']:.4f} ({s['at_seed']})"
        sd = "--" if s["seed_sd_structural"] is None else f"{s['seed_sd_structural']:.4f}"
        lines.append(f"| {ds} | {'yes' if s['same_seeds_completed'] else 'no'} | {diff} | {sd} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--structural", nargs="+", required=True)
    ap.add_argument("--full", nargs="+", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--config")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = [r for f in args.structural + args.full for r in json.load(open(f))
            if r.get("method") == "rare"]
    runs = {}
    for r in rows:
        key = (r["dataset"], int(r["params"]["SEED"]), task_of(r))
        if key in runs and runs[key]["experiment"] != r["experiment"]:
            raise ValueError(f"two runs for {key}: {runs[key]['experiment']}, {r['experiment']}")
        runs[key] = r
    done = sorted(r["experiment"] for r in runs.values() if r["status"] == "completed")
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    if args.config:
        fetch(done, results, os.path.expanduser(args.config))

    published = {e: json.loads((results / f"{e}.json").read_text()) for e in done}
    report = {"datasets": {}}
    for ds in sorted({d for d, _, _ in runs}):
        truth = {}
        for (d, _, task), r in runs.items():
            if d == ds and r["experiment"] in published:
                truth.setdefault(task, published[r["experiment"]]["ground_truth"])
        if set(truth) != {STRUCTURAL, FULL}:
            print(f"[WARN] {ds}: no completed run for {set((STRUCTURAL, FULL)) - set(truth)}; skipped")
            continue
        per_seed = {}
        for (d, seed, task), r in sorted(runs.items()):
            if d != ds:
                continue
            p = published.get(r["experiment"])
            per_seed.setdefault(seed, {})[task] = (
                None if p is None else one_run(p["scores"], truth[STRUCTURAL], truth[FULL]))
        report["datasets"][ds] = {"per_seed": per_seed, "summary": summarise(per_seed)}

    out = Path(args.out_dir)
    (out / "rare-labels-compare.json").write_text(json.dumps(report, indent=1))
    (out / "rare-labels-compare.md").write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
