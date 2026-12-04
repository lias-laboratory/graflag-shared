#!/usr/bin/env python3
"""Write jobs.json: a contested live check of `graflag run --exclusive`.

    python3 benchmark/exclusive_check/make_jobs.py   # writes benchmark/exclusive_check/jobs.json

The reference-detector campaign ran 184 exclusive runs without two of them
ever sharing a node, but its runs were too short to contend: no service was
created while all three nodes were busy, so it showed that one exclusive run
fits on every node, not that a second is kept off. Here six exclusive runs of
the longest one (LOF on Flickr, about 21 s of method time) are released at
once with six workers, onto three nodes. Fixed in advance (check.py):

* contested: at some moment four or more services are alive (created and not
  yet finished); otherwise the check is inconclusive, not passed;
* passed: contested, every run completed and verified, no run shares its node
  with another during method time, and never more than three in method time.

Result (2026-12-03): passed. All six services were alive at once and all six
runs completed and verified, one pair per node. The three created last (6 to
10 s after the first) did not start their method until a node had finished
its first run, 1.6 to 1.8 s after it: at most three in method time, and no
node held two.
"""
import json
from pathlib import Path

jobs = [{"method": "baselines", "dataset": "bond_inj_flickr", "label": "exclusive-check",
         "gpu": False, "exclusive": True, "repeat": 6,
         "params": {"DETECTOR": "lof", "SEED": 0}}]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j['repeat'] for j in jobs)} runs -> {out}")
