#!/usr/bin/env python3
"""Write jobs.json: AnoGraph with a hash that draws a different split per seed.

    python3 benchmark/universal_hash/make_jobs.py   # writes benchmark/universal_hash/jobs.json

Upstream's sketch hashes a node id x to (a*x + b) mod 32. An odd a splits the
nodes by x mod 32 whatever its value, an even one by a coarser power of two,
so AnoGraph's seeds draw the parity of a few multipliers, not partitions, and
a prime bucket count does not change that (31 split the nodes by x mod 31 at
every seed; methods/anograph/README.md). patches/0003 adds
_HASH_FAMILY=universal, ((a*x + b) mod P) mod 32 with P = 2^31 - 1, under
which each seed draws its own split. A sensitivity study for a supplementary
table; the main tables keep upstream's hash.

48 runs, each alone on its node (--exclusive), on the image the first job
builds with the patch (compare.py refuses a run that does not record the
family it was asked for, which only that image does):

* 8 controls: each of the 4 variants on DARPA and ISCX at seed 0 with the
  default family, parameters identical to benchmark/seeds/jobs.json.
* 40 universal runs: the same 8 configurations at seeds 0-4 with
  _HASH_FAMILY=universal.

Fixed in advance:

* The controls pass when validation/seed_check.py over this log and
  benchmark/seeds/private/seeds.jsonl finds one score vector at seed 0 in all
  8 groups: the patched image's default is upstream's run, score for score.
  If any control differs, the universal runs are not reported.
* Expected: five distinct score vectors in each universal configuration.
* Reported: each configuration's AUROC mean, standard deviation, minimum and
  maximum over the five universal seeds, beside the same over upstream's
  seeds 0-4 (benchmark/seeds), and whether upstream's seed-0 AUROC lies
  inside the universal range.
"""
import json
from pathlib import Path

jobs = []
for d in ("anograph_iscx", "anograph_darpa"):
    for alg in ("anograph", "anographk", "anoedgeg", "anoedgel"):
        jobs.append({"method": "anograph", "dataset": d, "label": "universal-hash-control",
                     "params": {"ALGORITHM": alg, "SEED": 0},
                     "gpu": False, "exclusive": True, "build": False})
        jobs += [{"method": "anograph", "dataset": d, "label": "universal-hash",
                  "params": {"ALGORITHM": alg, "HASH_FAMILY": "universal", "SEED": s},
                  "gpu": False, "exclusive": True, "build": False}
                 for s in range(5)]
# The first job rebuilds anograph:latest with patches/0003; the campaign holds
# every other job of the image until that build has finished.
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
