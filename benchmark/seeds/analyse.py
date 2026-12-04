#!/usr/bin/env python3
"""Summarise a seeded rerun against Phase A.

    cd graflag-shared && python3 benchmark/seeds/analyse.py --config CLUSTER.env
    python3 benchmark/seeds/analyse.py --config CLUSTER.env \
        --runs seeds-threads.jsonl --label seeds-1thread --out summary-threads.json
    python3 benchmark/seeds/analyse.py --config CLUSTER.env \
        --runs seeds-midas.jsonl --label seeds-midas --out summary-midas.json

Reads a campaign log under benchmark/seeds/private/ (default seeds.jsonl, the
AnoGraph and F-FADE rerun) and Phase A's records for the same methods,
collects the new runs' metrics with validation/collect.py, hashes every run's
published scores on the manager (validation/seed_check.py's probe, one remote
call), and writes a summary next to the log with, per configuration:

* Phase A's AUC-ROC over its five seeds and the number of distinct score
  vectors among them (1 means the seed reached nothing);
* the new runs' AUC-ROC mean, standard deviation and range over seeds 0-4,
  and their number of distinct score vectors;
* for AnoGraph and MIDAS, whether seed 0 published exactly Phase A's scores,
  which it must: seed 0 is now srand(1), the sequence of AnoGraph's
  never-seeded rand() and of MIDAS's old srand(0) and srand(1).

Runs under other labels in the same log (repeats) count towards seed_check's
same-seed comparison but not towards the per-seed AUCs.
"""
import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation"))
import seed_check  # noqa: E402
from clusterenv import assert_private  # noqa: E402

SEEDS = ROOT / "benchmark/seeds/private"
PHASE_A = ROOT / "benchmark/phase_a/private"


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", default="seeds.jsonl", help="campaign log under benchmark/seeds/private/")
    ap.add_argument("--label", default="seeds", help="the label whose runs give the per-seed AUCs")
    ap.add_argument("--out", default="summary.json", help="written under benchmark/seeds/private/")
    args = ap.parse_args()
    runs, out = SEEDS / args.runs, SEEDS / args.out

    new = [r for r in rows_of(runs) if r.get("status") == "completed"]
    methods = {r["method"] for r in new}
    old = [r for r in rows_of(PHASE_A / "phase-a.jsonl")
           if r["method"] in methods and r.get("status") == "completed"]
    old_metrics = json.loads((PHASE_A / "metrics.json").read_text())

    collected = out.with_name("collected-" + out.name)
    subprocess.run([sys.executable, str(ROOT / "validation/collect.py"), str(runs),
                    "--config", args.config, "--out", str(collected)], check=True,
                   cwd=ROOT / "validation")
    new_metrics = {r["experiment"]: r.get("metrics") or {}
                   for r in json.loads(collected.read_text()) if r.get("experiment")}

    from graflag.config import GraflagConfig as Config
    from graflag.ssh import SSHManager
    cfg = Config(os.path.expanduser(args.config))
    ssh = SSHManager(manager_ip=cfg.manager_ip, ssh_port=cfg.ssh_port,
                     ssh_key=cfg.ssh_key, batch_mode=True)
    names = sorted({r["experiment"] for r in new + old})
    done = ssh.execute(f"python3 -c {shlex.quote(seed_check.PROBE)} "
                       f"{shlex.quote(cfg.remote_shared_dir)} {shlex.quote(json.dumps(names))}")
    if done.returncode != 0:
        raise SystemExit(f"[ERROR] probe failed: {done.stderr.strip()[-300:]}")
    hashes = json.loads(done.stdout)

    def group(rows, label=None):
        g = defaultdict(dict)
        for r in rows:
            if label and r.get("label") != label:
                continue
            g[seed_check.config_key(r)][r["params"]["SEED"]] = r["experiment"]
        return g

    old_g, new_g = group(old), group(new, args.label)
    summary = []
    for key in sorted(new_g):
        method, dataset, rest = key
        nseeds, oseeds = new_g[key], old_g.get(key, {})
        auc_new = [new_metrics[e]["auc_roc"] for e in nseeds.values()
                   if new_metrics.get(e, {}).get("auc_roc") is not None]
        auc_old = [old_metrics[e]["auc_roc"] for e in oseeds.values() if e in old_metrics]
        entry = {
            "method": method, "dataset": dataset, "params": json.loads(rest),
            "phase_a": {"seeds": len(oseeds), "auc_roc": sorted(set(auc_old)),
                        "distinct_score_vectors": len({hashes[e]["sha256"] for e in oseeds.values()
                                                       if "sha256" in hashes.get(e, {})})},
            "seeded": {"seeds": len(nseeds),
                       "auc_roc_mean": round(statistics.mean(auc_new), 4) if auc_new else None,
                       "auc_roc_sd": round(statistics.stdev(auc_new), 4) if len(auc_new) > 1 else None,
                       "auc_roc_min": min(auc_new, default=None), "auc_roc_max": max(auc_new, default=None),
                       "auc_roc_by_seed": {str(s): new_metrics.get(e, {}).get("auc_roc")
                                           for s, e in sorted(nseeds.items())},
                       "distinct_score_vectors": len({hashes[e]["sha256"] for e in nseeds.values()
                                                      if "sha256" in hashes.get(e, {})})},
        }
        if method in ("anograph", "midas") and 0 in nseeds and 0 in oseeds:
            entry["seed0_equals_phase_a"] = (hashes[nseeds[0]].get("sha256")
                                             == hashes[oseeds[0]].get("sha256"))
        summary.append(entry)

    report = {"configurations": summary,
              "seed_check": seed_check.classify(new, hashes)}
    text = json.dumps(report, indent=1, sort_keys=True)
    assert_private(text, out)
    out.write_text(text + "\n")

    print(f"{'method':9} {'dataset':15} {'variant':10} {'Phase A AUC':>12} {'vec':>3}  "
          f"{'seeded mean+-sd':>16} {'range':>15} {'vec':>3}  seed0=A")
    for e in summary:
        p, s = e["phase_a"], e["seeded"]
        old_auc = "/".join(f"{a:.4f}" for a in p["auc_roc"])
        variant = e["params"].get("ALGORITHM") or e["params"].get("CORE") or ""
        print(f"{e['method']:9} {e['dataset']:15} {variant:10} "
              f"{old_auc:>12} {p['distinct_score_vectors']:>3}  "
              f"{s['auc_roc_mean']:.4f} +- {s['auc_roc_sd']:.4f} "
              f"{s['auc_roc_min']:.4f}-{s['auc_roc_max']:.4f} {s['distinct_score_vectors']:>3}  "
              f"{e.get('seed0_equals_phase_a', '')}")
    sc = report["seed_check"]
    print(f"[INFO] seed_check on the new runs: {len(sc['inert'])} inert, "
          f"{len(sc['same_seed_differs'])} with one seed giving different scores")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
