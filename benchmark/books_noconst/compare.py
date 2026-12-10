#!/usr/bin/env python3
"""Compare each method on bond_books and on bond_books_noconst, seed by seed.

    python3 benchmark/books_noconst/compare.py --config CLUSTER.env \
        --books COLLECTED.json [COLLECTED.json ...] --noconst COLLECTED.json --out OUT.json [--md OUT.md]
    python3 benchmark/books_noconst/compare.py --render OUT.json --md OUT.md

--books takes the collect.py outputs behind the main tables' bond_books cells
(benchmark/tables/private/make.sh lists them); --noconst the one from
benchmark/books_noconst. For a configuration and seed with several bond_books
runs, the run with the highest label priority in benchmark/tables.py wins, as
it does in the tables, then the earliest.

Per configuration (method and parameters other than SEED) it reports the
five-seed AUROC mean and sd on both graphs and the rule fixed in
make_jobs.py: "affected" when the mean moves by more than twice the larger sd,
or by more than 0.01 when both sds are 0. Per seed, the manager counts the
distinct score values of both runs and the Spearman correlation between the
two vectors (ties averaged), in one remote call; no score array leaves the
cluster.
"""

import argparse
import json
import os
import shlex
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, str(ROOT / "benchmark"))

PROBE = r'''
import json, math, os, sys
import numpy as np
shared, pairs = sys.argv[1], json.loads(sys.argv[2])

def scores(name):
    with open(os.path.join(shared, "experiments", name, "results.json")) as f:
        r = json.load(f)
    return np.asarray(r["scores"], dtype=float)

def ranks(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]

out = {}
for key, (a, b) in pairs.items():
    try:
        x, y = scores(a), scores(b)
        if len(x) != len(y):
            raise ValueError(f"{len(x)} and {len(y)} scores")
        rx, ry = ranks(x), ranks(y)
        rho = float(np.corrcoef(rx, ry)[0, 1]) if rx.std() > 0 and ry.std() > 0 else None
        out[key] = {"distinct_books": int(len(np.unique(x))), "distinct_noconst": int(len(np.unique(y))),
                    "spearman": rho}
    except Exception as e:
        out[key] = {"error": repr(e)[:200]}
print(json.dumps(out))
'''


def load(paths, dataset):
    rows = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        rows += [r for r in data if r.get("dataset") == dataset and r.get("status") == "completed"]
    return rows


def config_key(r):
    params = {k: v for k, v in (r.get("params") or {}).items() if k != "SEED"}
    return r["method"], json.dumps(params, sort_keys=True)


def pick(rows, priority):
    """{(config, seed): row}: highest label priority, then the earliest experiment."""
    best = {}
    for r in sorted(rows, key=lambda r: (-priority.get(r.get("label"), 0), r["experiment"])):
        if r.get("label") not in priority and r.get("label") != "books-noconst":
            continue
        best.setdefault((config_key(r), (r.get("params") or {}).get("SEED")), r)
    return best


def markdown(compared):
    """The comparison as a Markdown table, largest change first: what is published."""
    rows = ["| Method | bond_books AUROC | Without the constant | Change | Bound | Affected "
            "| Distinct scores (median over seeds) | Spearman (median) |",
            "|---|---|---|---|---|---|---|---|"]
    for e in sorted(compared["configurations"], key=lambda e: -abs(e.get("change", 0))):
        if "change" not in e:
            continue
        name = e["method"] + "".join(f" ({v})" for v in e["params"].values())
        seeds = e["per_seed"]
        distinct = (f"{st.median(x['distinct_books'] for x in seeds):,.0f} -> "
                    f"{st.median(x['distinct_noconst'] for x in seeds):,.0f}")
        rho = st.median(x["spearman"] for x in seeds)
        rows.append(f"| {name} | {e['books_mean']:.4f} +- {e['books_sd']:.4f} "
                    f"| {e['noconst_mean']:.4f} +- {e['noconst_sd']:.4f} | {e['change']:+.4f} "
                    f"| {e['bound']:.4f} | {'yes' if e['affected'] else 'no'} | {distinct} | {rho:.2f} |")
    n = sum(1 for e in compared["configurations"] if e.get("affected"))
    rows.append("")
    rows.append(f"{n} of {sum(1 for e in compared['configurations'] if 'change' in e)} "
                f"configurations affected (seeds {', '.join(map(str, compared['configurations'][0]['seeds']))}).")
    if compared["without_books_run"]:
        rows.append(f"Without a bond_books run to compare: {'; '.join(compared['without_books_run'])}.")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config")
    ap.add_argument("--books", nargs="+")
    ap.add_argument("--noconst")
    ap.add_argument("--out", help="the comparison as JSON")
    ap.add_argument("--render", help="an --out file to turn into Markdown, without the cluster")
    ap.add_argument("--md", help="also write the comparison as a Markdown table here")
    args = ap.parse_args()

    from clusterenv import assert_private
    if args.render:
        if not args.md:
            ap.error("--render needs --md")
        text = markdown(json.loads(Path(args.render).read_text()))
        assert_private(text, args.md)
        Path(args.md).write_text(text)
        print(f"[OK] {args.md}")
        return
    if not (args.config and args.books and args.noconst and args.out):
        ap.error("--config, --books, --noconst and --out are required unless --render is given")

    from tables import PRIORITY
    from graflag.config import GraflagConfig as Config
    from graflag.ssh import SSHManager

    books = pick(load(args.books, "bond_books"), PRIORITY)
    noconst = pick(load([args.noconst], "bond_books_noconst"), {"books-noconst": 1})
    pairs = {f"{cfg[0]}|{cfg[1]}|{seed}": [books[(cfg, seed)]["experiment"], r["experiment"]]
             for (cfg, seed), r in noconst.items() if (cfg, seed) in books}

    cfg = Config(os.path.expanduser(args.config))
    ssh = SSHManager(manager_ip=cfg.manager_ip, ssh_port=cfg.ssh_port,
                     ssh_key=cfg.ssh_key, batch_mode=True)
    result = ssh.execute(f"python3 -c {shlex.quote(PROBE)} "
                         f"{shlex.quote(cfg.remote_shared_dir)} {shlex.quote(json.dumps(pairs))}")
    if result.returncode != 0:
        raise SystemExit(f"[ERROR] probe failed: {result.stderr.strip()[-500:]}")
    probe = json.loads(result.stdout)

    report = []
    for config in sorted({c for c, _ in noconst}):
        seeds = sorted(s for c, s in noconst if c == config and (c, s) in books)
        a = [books[(config, s)]["metrics"]["auc_roc"] for s in seeds]
        b = [noconst[(config, s)]["metrics"]["auc_roc"] for s in seeds]
        per_seed = [dict(seed=s, books=x, noconst=y, **probe.get(f"{config[0]}|{config[1]}|{s}", {}))
                    for s, x, y in zip(seeds, a, b)]
        entry = {"method": config[0], "params": json.loads(config[1]), "seeds": seeds,
                 "per_seed": per_seed}
        if len(seeds) >= 2:
            ma, mb, sa, sb = st.mean(a), st.mean(b), st.stdev(a), st.stdev(b)
            bound = 2 * max(sa, sb) if max(sa, sb) > 0 else 0.01
            entry.update(books_mean=ma, books_sd=sa, noconst_mean=mb, noconst_sd=sb,
                         change=mb - ma, bound=bound, affected=abs(mb - ma) > bound)
        report.append(entry)
    missing = sorted(f"{c[0]} {c[1]} seed {s}" for c, s in noconst if (c, s) not in books)

    compared = {"configurations": report, "without_books_run": missing}
    text = json.dumps(compared, indent=1)
    assert_private(text, args.out)
    Path(args.out).write_text(text + "\n")
    if args.md:
        table = markdown(compared)
        assert_private(table, args.md)
        Path(args.md).write_text(table)
    for e in sorted(report, key=lambda e: -abs(e.get("change", 0))):
        params = " ".join(f"{k}={v}" for k, v in e["params"].items())
        if "change" not in e:
            print(f"[INFO] {e['method']} {params}: {len(e['seeds'])} paired seed(s), not judged")
            continue
        rho = [p.get("spearman") for p in e["per_seed"]]
        rho = ", ".join("--" if r is None else f"{r:.2f}" for r in rho)
        dist = ", ".join(f"{p.get('distinct_books')}->{p.get('distinct_noconst')}" for p in e["per_seed"])
        print(f"[{'WARN' if e['affected'] else 'OK'}] {e['method']} {params}: "
              f"{e['books_mean']:.4f} +- {e['books_sd']:.4f} -> {e['noconst_mean']:.4f} +- "
              f"{e['noconst_sd']:.4f} (change {e['change']:+.4f}, bound {e['bound']:.4f}); "
              f"Spearman {rho}; distinct {dist}")
    if missing:
        print(f"[WARN] {len(missing)} runs on bond_books_noconst have no bond_books run to pair with")
    print(f"[OK] {sum(e.get('affected', False) for e in report)} of {len(report)} configurations "
          f"affected; wrote {args.out}")


if __name__ == "__main__":
    main()
