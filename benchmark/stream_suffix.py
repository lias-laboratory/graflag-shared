#!/usr/bin/env python3
"""Edge-stream AUROC over identical edges: the suffix F-FADE scores.

    cd graflag-shared && python3 benchmark/stream_suffix.py --config CLUSTER.env \\
        --tables benchmark/tables/private/tables.json --out benchmark/tables/private/stream-suffix.json

F-FADE scores no edge before its setup prefix, so its AUROC is over a suffix
of the stream while MIDAS and AnoEdge score every edge (PROTOCOL.md, "Data
and splits"). This restricts every edge-stream method to the edges F-FADE
scored, so the comparison is over identical edges.

That restriction is only valid if the streams line up, which is checked
rather than assumed: every run's last N published labels must equal F-FADE's
N labels exactly, or that run is reported as misaligned and gets no number.
The runs are the ones benchmark/tables.py chose for each cell. Everything is
computed on the manager in one remote call; no score array leaves it.
"""
import argparse
import json
import os
import shlex
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH_STREAM = {"AnoGraph", "AnoGraph-K"}
STREAMS = ("anograph_darpa", "anograph_iscx")

PROBE = r'''
import json, sys
import numpy as np

def auc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; non-finite scores dropped."""
    s = np.asarray(scores, dtype=float); y = np.asarray(labels).astype(bool)
    keep = np.isfinite(s); s, y = s[keep], y[keep]
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return None, int((~keep).sum())
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg_rank = upper - (counts - 1) / 2.0
    r = avg_rank[inv]
    return float((r[y].sum() - pos * (pos + 1) / 2.0) / (pos * neg)), int((~keep).sum())

def flat(v):
    out = []
    for x in v:
        if isinstance(x, list): out.extend(flat(x))
        else: out.append(x)
    return out

def load(shared, name):
    r = json.load(open(f"{shared}/experiments/{name}/results.json"))
    return flat(r["scores"]), flat(r["ground_truth"])

shared, plan = sys.argv[1], json.loads(sys.argv[2])
out = {}
for dataset, p in plan.items():
    ref_s, ref_y = load(shared, p["reference"][0])
    ref_y = np.asarray(ref_y).astype(bool)
    n = len(ref_y)
    res = {"suffix_edges": n, "runs": {}}
    for name, exps in [("F-FADE", p["reference"])] + list(p["others"].items()):
        for e in exps:
            s, y = load(shared, e)
            y = np.asarray(y).astype(bool)
            row = {"total": len(y)}
            if len(y) < n or not np.array_equal(y[-n:], ref_y) or len(s) != len(y):
                row["misaligned"] = True
            else:
                row["auc_suffix"], row["dropped"] = auc(s[-n:], y[-n:])
                row["auc_all"], _ = auc(s, y)
            res["runs"].setdefault(name, {})[e] = row
    out[dataset] = res
print(json.dumps(out))
'''


def plan_from(tables):
    """{dataset: {"reference": [F-FADE runs], "others": {name: [runs]}}} from tables.json."""
    plan = {d: {"reference": [], "others": {}} for d in STREAMS}
    for key, cell in tables["static"].items():
        name, dataset = key.split("|")
        if dataset not in plan or name in GRAPH_STREAM or cell.get("auc_roc") is None:
            continue
        exps = [e for s, e in sorted(cell["experiments"].items())
                if e and s not in cell.get("not_scored", {})]
        if name == "F-FADE":
            plan[dataset]["reference"] = exps
        else:
            plan[dataset]["others"][name] = exps
    for d, p in plan.items():
        if not p["reference"]:
            raise SystemExit(f"[ERROR] no scored F-FADE run on {d} in the tables")
    return plan


def summarise(result):
    rows = []
    for dataset, res in result.items():
        for name, runs in res["runs"].items():
            mis = [e for e, r in runs.items() if r.get("misaligned")]
            suf = [r["auc_suffix"] for r in runs.values() if r.get("auc_suffix") is not None]
            full = [r["auc_all"] for r in runs.values() if r.get("auc_all") is not None]
            rows.append({"dataset": dataset, "method": name, "runs": len(runs), "misaligned": len(mis),
                         "suffix_edges": res["suffix_edges"],
                         "total_edges": max(r["total"] for r in runs.values()),
                         "auc_suffix_mean": statistics.mean(suf) if suf else None,
                         "auc_suffix_sd": statistics.stdev(suf) if len(suf) > 1 else None,
                         "auc_all_mean": statistics.mean(full) if full else None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--tables", required=True, help="benchmark/tables.py's tables.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "validation"))
    from clusterenv import assert_private
    from graflag.config import GraflagConfig as Config
    from graflag.ssh import SSHManager

    plan = plan_from(json.loads(Path(args.tables).read_text()))
    cfg = Config(os.path.expanduser(args.config))
    ssh = SSHManager(manager_ip=cfg.manager_ip, ssh_port=cfg.ssh_port, ssh_key=cfg.ssh_key, batch_mode=True)
    done = ssh.execute(f"python3 -c {shlex.quote(PROBE)} {shlex.quote(cfg.remote_shared_dir)} "
                       f"{shlex.quote(json.dumps(plan))}")
    if done.returncode != 0:
        raise SystemExit(f"[ERROR] probe failed: {done.stderr.strip()[-400:]}")
    result = json.loads(done.stdout)
    rows = summarise(result)
    text = json.dumps({"plan": plan, "result": result, "summary": rows}, indent=1, sort_keys=True)
    assert_private(text, args.out)
    Path(args.out).write_text(text + "\n")

    md = ["## Edge stream, AUROC over the edges F-FADE scores", "",
          "Generated by `benchmark/stream_suffix.py`. Every run's last labels equal F-FADE's",
          "exactly (else it would be listed as misaligned and get no number).", "",
          "| Method | " + " | ".join(f"{d} suffix | {d} all" for d in STREAMS) + " |",
          "|---|" + "---|---|" * len(STREAMS)]
    by = {(r["method"], r["dataset"]): r for r in rows}
    cell = lambda r, k: (f"{r[k + '_mean']:.4f}" if r and r.get(k + "_mean") is not None   # noqa: E731
                         else ("misaligned" if r and r["misaligned"] else "--"))
    for name in sorted({r["method"] for r in rows}):
        md.append(f"| {name} | " + " | ".join(f"{cell(by.get((name, d)), 'auc_suffix')} | "
                                              f"{cell(by.get((name, d)), 'auc_all')}" for d in STREAMS) + " |")
    stream_total = {d: max(r["total_edges"] for r in rows if r["dataset"] == d) for d in STREAMS
                    if any(r["dataset"] == d for r in rows)}
    md += ["", "Edges F-FADE scores: " + ", ".join(
        f"{d} {by[('F-FADE', d)]['suffix_edges']:,} of {stream_total[d]:,}"
        for d in STREAMS if ("F-FADE", d) in by) + "; the other methods score every edge."]
    mdtext = "\n".join(md)
    md_path = Path(args.out).with_suffix(".md")
    assert_private(mdtext, md_path)
    md_path.write_text(mdtext + "\n")

    print(f"{'dataset':15} {'method':10} {'runs':>4} {'misal.':>6} {'edges scored':>13}  "
          f"{'AUROC suffix':>18}  {'AUROC all':>9}")
    for r in sorted(rows, key=lambda r: (r["dataset"], r["method"])):
        suf = (f"{r['auc_suffix_mean']:.4f} +- {r['auc_suffix_sd']:.4f}" if r["auc_suffix_sd"] is not None
               else f"{r['auc_suffix_mean']:.4f}" if r["auc_suffix_mean"] is not None else "--")
        full = f"{r['auc_all_mean']:.4f}" if r["auc_all_mean"] is not None else "--"
        print(f"{r['dataset']:15} {r['method']:10} {r['runs']:>4} {r['misaligned']:>6} "
              f"{r['suffix_edges']:>6}/{r['total_edges']:<7} {suf:>18}  {full:>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
