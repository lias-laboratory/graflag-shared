#!/usr/bin/env python3
"""Write jobs.json for the seeded rerun of AnoGraph and F-FADE.

    python3 benchmark/seeds/make_jobs.py   # writes benchmark/seeds/jobs.json

In Phases A and A-2 the seed reached neither method. AnoGraph's hash functions
came from a rand() upstream never seeds, so its five seeds were one run
repeated; F-FADE ran upstream's main.py in a subprocess that seed_all() never
reached, so its runs varied even at the same seed. Both are fixed
(methods/anograph/patches/0002-seed-hash-functions.patch, F-FADE's seeded
subprocess), and this reruns every Phase A configuration of the two methods:
AnoGraph's four algorithms and F-FADE on DARPA and ISCX, seeds 0-4.

Placement as in Phase A-2: every job reserves its node's GPU so that it has
the node to itself, and computes on the CPU (neither method has GPU code in
use here). Run with campaign.py --timeout-s 14400.

Checks the jobs are built to answer, run first:
* anograph on ISCX at seed 0 is srand(1), the sequence of upstream's
  never-seeded rand(): its scores must equal Phase A's bit for bit, and the
  other four seeds must differ from it;
* f_fade on ISCX at seed 0 runs twice (label seeds-repeat): the two runs must
  agree, which no two unseeded runs did.
"""
import json
from pathlib import Path

SEEDS = range(5)
STREAMS = ["anograph_iscx", "anograph_darpa"]
ALGORITHMS = ["anograph", "anographk", "anoedgeg", "anoedgel"]


def job(method, dataset, seed, extra=None, label="seeds", **more):
    return dict({"method": method, "dataset": dataset, "label": label,
                 "params": dict(extra or {}, SEED=seed), "gpu": True}, **more)


jobs = [job("anograph", "anograph_iscx", 0, {"ALGORITHM": "anograph"}, build=True),
        job("f_fade", "anograph_iscx", 0, build=True),
        job("f_fade", "anograph_iscx", 0, label="seeds-repeat")]
for a in ALGORITHMS:
    jobs += [job("anograph", d, s, {"ALGORITHM": a}) for d in STREAMS for s in SEEDS]
jobs += [job("f_fade", d, s) for d in STREAMS for s in SEEDS]
seen, unique = set(), []
for j in jobs:
    k = (j["method"], j["dataset"], j["label"], json.dumps(j["params"], sort_keys=True))
    if k not in seen:
        seen.add(k)
        unique.append(j)
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(unique, indent=1) + "\n")
print(f"[OK] {len(unique)} jobs -> {out}")
