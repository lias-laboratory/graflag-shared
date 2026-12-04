#!/usr/bin/env python3
"""Write jobs.json: AnoGraph and MIDAS with a prime number of buckets.

    python3 benchmark/prime_buckets/make_jobs.py   # writes benchmark/prime_buckets/jobs.json

Both sketches hash a key to (k * p1 + p2) mod B with B a power of two (32 for
AnoGraph, 1024 for MIDAS). An odd p1 then buckets keys by k mod B whatever the
seed, so the seeds draw little more than the parity of a few multipliers
(see both READMEs), and the spread over seeds understates what random hash
functions would give. The premise, written before the runs, was that with a
prime B, (k * p1 + p2) mod B is a random hash family. That holds for MIDAS
only, and because its hash wraps in 32-bit int (2^32 is a multiple of 1024,
not of 1021); for AnoGraph, whose products do not wrap, every seed splits
the nodes by id mod 31 (both READMEs give the result). This is a sensitivity
study, a supplementary table: the main tables keep upstream's settings.

Every configuration of the seeded reruns (AnoGraph's 4 variants and MIDAS's
3 cores on DARPA and ISCX, seeds 0-4) at the nearest prime below upstream's
bucket count: _NUM_BUCKETS=31, _NUM_COLUMN=1021. Each job reserves its node's
GPU, as in Phase A-2, so it runs alone; neither method uses the GPU.
Expected, fixed in advance: five distinct score vectors per configuration.
Result: 12 of 14; AnoEdge-L gave two per dataset, and every AnoGraph variant's
AUROC has a standard deviation of at most 0.0001 over the seeds.
"""
import json
from pathlib import Path

jobs = []
for d in ("anograph_iscx", "anograph_darpa"):
    for alg in ("anograph", "anographk", "anoedgeg", "anoedgel"):
        jobs += [{"method": "anograph", "dataset": d, "label": "prime-buckets",
                  "params": {"ALGORITHM": alg, "NUM_BUCKETS": 31, "SEED": s}, "gpu": True}
                 for s in range(5)]
    for core in ("normal", "relational", "filtering"):
        jobs += [{"method": "midas", "dataset": d, "label": "prime-buckets",
                  "params": {"CORE": core, "NUM_COLUMN": 1021, "SEED": s}, "gpu": True}
                 for s in range(5)]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
