#!/usr/bin/env python3
"""AnoGraph under upstream's hash and under a universal hash family.

    python3 benchmark/universal_hash/compare.py \
        --upstream benchmark/seeds/private/collected.json \
        --universal benchmark/universal_hash/private/collected.json \
        --seed-check benchmark/universal_hash/private/seed-check.json \
        --out-dir benchmark/universal_hash/private

--seed-check is validation/seed_check.py run over benchmark/seeds' log and
this campaign's together, so that each control (default family, seed 0, on
the image built with patches/0003) falls in one group with upstream's own
seed-0 run. Every run of this campaign must record the hash family it was
asked for, which only the patched image does; otherwise this exits 1. The rule, fixed in make_jobs.py before any run: the universal
runs are reported only when all 8 controls published one score vector with
that run. Otherwise this prints which control differed and exits 1, writing
nothing.

Writes universal-hash-compare.md and .json: per variant and dataset, the
AUROC over upstream's seeds 0-4 and over the five universal seeds (mean,
standard deviation, minimum, maximum), the distinct score vectors among the
universal seeds, and whether upstream's seed-0 AUROC lies inside the
universal range.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

UNIVERSAL = "universal"
NAMES = {"anograph": "AnoGraph", "anographk": "AnoGraph-K",
         "anoedgeg": "AnoEdge-G", "anoedgel": "AnoEdge-L"}


def family_of(row):
    return (row.get("params") or {}).get("HASH_FAMILY", "upstream")


def usable(row):
    return (row.get("method") == "anograph" and row.get("status") == "completed"
            and row.get("run_ok") and (row.get("verify") or {}).get("failed") == 0
            and (row.get("metrics") or {}).get("auc_roc") is not None)


def wrong_image(universal_rows):
    """Runs of this campaign whose results do not record the family asked for.

    Only the image built with patches/0003 records hash_family; an older one
    drops _HASH_FAMILY silently and runs upstream's hash, which would pass a
    control without testing the patch and label upstream's runs "universal".
    """
    return [f"{r.get('experiment')}: asked {family_of(r)}, recorded "
            f"{(r.get('method_parameters') or {}).get('hash_family')}"
            for r in universal_rows
            if r.get("method") == "anograph" and r.get("status") == "completed"
            and (r.get("method_parameters") or {}).get("hash_family") != family_of(r)]


def controls(seed_check, configs):
    """{(dataset, algorithm): 'passed' | reason} from seed_check's repeated_seeds."""
    found = {}
    for g in seed_check.get("repeated_seeds", []):
        params = g.get("params") or {}
        if g.get("method") != "anograph" or set(params) != {"ALGORITHM"}:
            continue
        key = (g["dataset"], params["ALGORITHM"])
        if "universal-hash-control" not in g.get("labels", []):
            continue
        runs, vectors = g.get("runs_per_seed", {}).get("0", 0), g.get("vectors_per_seed", {}).get("0")
        found[key] = ("passed" if runs >= 2 and vectors == 1 else
                      f"{vectors} score vectors in {runs} runs at seed 0")
    return {k: found.get(k, "no seed-0 pair with upstream's run") for k in configs}


def distinct_vectors(seed_check, dataset, algorithm, n_runs):
    """Distinct universal score vectors: seed_check lists a group only when its seeds coincide."""
    want = {"ALGORITHM": algorithm, "HASH_FAMILY": UNIVERSAL}
    for g in seed_check.get("inert", []) + seed_check.get("seeds_coincide", []):
        if g.get("method") == "anograph" and g.get("dataset") == dataset and g.get("params") == want:
            return g["distinct_score_vectors"]
    return n_runs


def spread(values):
    if not values:
        return None
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "n": len(values)}


def by_config(rows, family):
    out = {}
    for r in rows:
        if usable(r) and family_of(r) == family:
            key = (r["dataset"], r["params"]["ALGORITHM"])
            out.setdefault(key, {})[int(r["params"]["SEED"])] = r["metrics"]["auc_roc"]
    return out


def compare(upstream_rows, universal_rows, seed_check):
    bad = wrong_image(universal_rows)
    if bad:
        raise ValueError("not run on the image with patches/0003: " + "; ".join(bad))
    up = by_config([r for r in upstream_rows if "HASH_FAMILY" not in (r.get("params") or {})], "upstream")
    uni = by_config(universal_rows, UNIVERSAL)
    configs = sorted(set(up) | set(uni))
    ctl = controls(seed_check, configs)
    failed = {k: v for k, v in ctl.items() if v != "passed"}
    if failed:
        return None, failed
    report = []
    for ds, alg in configs:
        u, v = up.get((ds, alg), {}), uni.get((ds, alg), {})
        su, sv = spread(list(u.values())), spread(list(v.values()))
        seed0 = u.get(0)
        report.append({"dataset": ds, "algorithm": alg, "upstream": su, "universal": sv,
                       "upstream_seed0": seed0,
                       "seed0_inside_universal_range": (None if seed0 is None or sv is None
                                                        else sv["min"] <= seed0 <= sv["max"]),
                       "universal_distinct_vectors": distinct_vectors(seed_check, ds, alg, len(v)),
                       "universal_seeds": sorted(v)})
    return report, {}


def fmt(s):
    return "--" if not s else f"{s['mean']:.4f} +- {s['sd']:.4f} ({s['min']:.4f} to {s['max']:.4f})"


def markdown(report):
    lines = ["| Variant | Dataset | Upstream hash, seeds 0-4 | Universal hash, seeds 0-4 "
             "| Distinct universal vectors | Upstream seed 0 inside the universal range |",
             "|---" * 6 + "|"]
    for r in report:
        inside = {True: "yes", False: "no", None: "--"}[r["seed0_inside_universal_range"]]
        lines.append(f"| {NAMES.get(r['algorithm'], r['algorithm'])} | {r['dataset']} | {fmt(r['upstream'])} "
                     f"| {fmt(r['universal'])} | {r['universal_distinct_vectors']} of "
                     f"{len(r['universal_seeds'])} | {inside} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upstream", nargs="+", required=True)
    ap.add_argument("--universal", nargs="+", required=True)
    ap.add_argument("--seed-check", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    load = lambda files: [r for f in files for r in json.load(open(f))]
    try:
        report, failed = compare(load(args.upstream), load(args.universal), json.load(open(args.seed_check)))
    except ValueError as e:
        print(f"[ERROR] {e}")
        return 1
    if failed:
        for (ds, alg), why in sorted(failed.items()):
            print(f"[ERROR] control {alg} on {ds}: {why}")
        print("[ERROR] the patched image's default is not upstream's run; universal runs not reported")
        return 1
    out = Path(args.out_dir)
    (out / "universal-hash-compare.json").write_text(json.dumps(report, indent=1))
    (out / "universal-hash-compare.md").write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
