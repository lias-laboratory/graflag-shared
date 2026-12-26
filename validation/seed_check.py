#!/usr/bin/env python3
"""Find seeds that change nothing, and seeds that do not reproduce a run.

    python3 validation/seed_check.py LOG.jsonl [LOG.jsonl ...] --config CLUSTER.env
        --out SUMMARY.json

A benchmark that reports a spread over seeds assumes the seed reaches the
method. It did not reach two of them: AnoGraph's hash functions came from a
rand() upstream never seeds, so five seeds were one run five times, and F-FADE
ran upstream's main.py in a subprocess the seed never reached, so the same seed
gave different runs. Neither failed anything; both were found by reading code.
This makes the check mechanical.

Runs are grouped by configuration: method, dataset and parameters other than
SEED (the campaign label is not part of it, so the same configuration run in
two phases is one group). For every completed run the manager hashes the
published score vector, in **one** remote call; no score array leaves the
cluster. Then, per group:

* ``inert``: two or more different seeds and a single score vector among them.
  The seed reaches nothing, or the method is deterministic; the method's README
  has to say which.
* ``same_seed_differs``: one seed with more than one score vector. On a GPU
  that can be floating point; on a CPU it means the seed does not fix the run.
* ``repeated_seeds``: every group with a seed run more than once, with the
  runs and the distinct score vectors at each such seed, including the seeds
  whose runs agree, so that "one vector" is recorded rather than inferred from
  a group's absence from ``same_seed_differs``.
* ``seeds_coincide``: different seeds that published the same score vector,
  in a group that is not inert. The seed reaches the method but draws from
  fewer outcomes than seeds: AnoGraph's seeds 1 and 2 publish identical
  AnoEdge-L scores, because both draw odd hash multipliers mod 32.

A group with one run says nothing either way and is counted, not judged.
"""

import argparse
import json
import os
import shlex
from collections import defaultdict
from pathlib import Path

PROBE = r'''
import hashlib, json, math, os, sys
shared, names = sys.argv[1], json.loads(sys.argv[2])

def flat(x, out):
    if isinstance(x, list):
        for v in x:
            flat(v, out)
    else:
        out.append(x)
    return out

out = {}
for name in names:
    p = os.path.join(shared, "experiments", name, "results.json")
    try:
        with open(p) as fh:
            scores = flat(json.load(fh).get("scores") or [], [])
    except Exception as e:
        out[name] = {"error": type(e).__name__}
        continue
    text = json.dumps([float(v) for v in scores], separators=(",", ":"))
    out[name] = {"n": len(scores), "sha256": hashlib.sha256(text.encode()).hexdigest()}
print(json.dumps(out))
'''


def config_key(row: dict) -> tuple:
    """A run's configuration without its seed or campaign label."""
    rest = {k: v for k, v in (row.get("params") or {}).items() if k != "SEED"}
    return (row["method"], row["dataset"], json.dumps(rest, sort_keys=True))


def seed_of(row: dict):
    return (row.get("params") or {}).get("SEED")


def classify(rows: list, hashes: dict) -> dict:
    """Group completed runs by configuration and judge each group.

    rows: campaign log rows (method, dataset, params, experiment, status, gpu,
    label). hashes: {experiment: {"sha256": ..., "n": ...}} from the probe.
    """
    groups = defaultdict(list)
    for r in rows:
        h = hashes.get(r.get("experiment") or "", {})
        if r.get("status") != "completed" or "sha256" not in h:
            continue
        groups[config_key(r)].append((seed_of(r), h["sha256"], r))

    report = {"groups": 0, "single_run": 0, "inert": [], "same_seed_differs": [],
              "repeated_seeds": [], "seeds_coincide": [], "seeds_differ": 0}
    for (method, dataset, rest), runs in sorted(groups.items()):
        report["groups"] += 1
        if len(runs) < 2:
            report["single_run"] += 1
            continue
        by_seed, runs_at = defaultdict(set), defaultdict(int)
        for seed, digest, _ in runs:
            by_seed[seed].add(digest)
            runs_at[seed] += 1
        entry = {"method": method, "dataset": dataset, "params": json.loads(rest),
                 "runs": len(runs), "seeds": sorted(by_seed, key=str),
                 "distinct_score_vectors": len({d for _, d, _ in runs}),
                 "labels": sorted({r.get("label", "") for _, _, r in runs}),
                 "gpu": sorted({bool(r.get("gpu")) for _, _, r in runs}),
                 "experiments": sorted(r["experiment"] for _, _, r in runs)}
        varied = {str(s): len(d) for s, d in by_seed.items() if len(d) > 1}
        if varied:
            report["same_seed_differs"].append(dict(entry, vectors_per_seed=varied))
        repeated = sorted((s for s, n in runs_at.items() if n > 1), key=str)
        if repeated:
            report["repeated_seeds"].append(dict(
                entry, runs_per_seed={str(s): runs_at[s] for s in repeated},
                vectors_per_seed={str(s): len(by_seed[s]) for s in repeated}))
        if len(by_seed) >= 2 and entry["distinct_score_vectors"] == 1:
            report["inert"].append(entry)
        elif len(by_seed) >= 2:
            report["seeds_differ"] += 1
            seeds_of = defaultdict(set)
            for seed, digest, _ in runs:
                seeds_of[digest].add(seed)
            shared = [sorted(s, key=str) for s in seeds_of.values() if len(s) > 1]
            if shared:
                report["seeds_coincide"].append(dict(entry, same_scores=sorted(shared, key=str)))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from graflag.config import GraflagConfig as Config
    from graflag.ssh import SSHManager
    from clusterenv import assert_private

    rows = [json.loads(line) for log in args.logs
            for line in Path(log).read_text().splitlines() if line.strip()]
    names = sorted({r["experiment"] for r in rows
                    if r.get("experiment") and r.get("status") == "completed"})
    cfg = Config(os.path.expanduser(args.config))
    ssh = SSHManager(manager_ip=cfg.manager_ip, ssh_port=cfg.ssh_port,
                     ssh_key=cfg.ssh_key, batch_mode=True)
    result = ssh.execute(f"python3 -c {shlex.quote(PROBE)} "
                         f"{shlex.quote(cfg.remote_shared_dir)} {shlex.quote(json.dumps(names))}")
    if result.returncode != 0:
        raise SystemExit(f"[ERROR] probe failed: {result.stderr.strip()[-500:]}")
    hashes = json.loads(result.stdout)
    unreadable = sorted(n for n, h in hashes.items() if "error" in h)

    report = classify(rows, hashes)
    report["runs_hashed"] = len(names) - len(unreadable)
    report["unreadable"] = unreadable
    text = json.dumps(report, indent=1, sort_keys=True)
    assert_private(text, args.out)
    Path(args.out).write_text(text + "\n")

    print(f"[INFO] {report['runs_hashed']} runs in {report['groups']} configurations "
          f"({report['single_run']} with a single run)")
    for e in report["inert"]:
        print(f"[WARN] inert seed: {e['method']} on {e['dataset']} {e['params'] or ''} -- "
              f"{len(e['seeds'])} seeds, one score vector")
    for e in report["same_seed_differs"]:
        # The job's gpu flag is a reservation, not the device: one campaign reserved a
        # GPU for CPU methods to keep them alone on a node.
        print(f"[WARN] same seed, different scores (gpu flag {e['gpu']}, labels {e['labels']}): "
              f"{e['method']} on {e['dataset']} {e['params'] or ''} -- {e['vectors_per_seed']}")
    for e in report["seeds_coincide"]:
        print(f"[INFO] seeds with identical scores: {e['method']} on {e['dataset']} "
              f"{e['params'] or ''} -- {e['same_scores']}")
    if unreadable:
        print(f"[WARN] {len(unreadable)} results.json could not be read")
    print(f"[OK] {report['seeds_differ']} configurations whose seeds give different scores; "
          f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
