#!/usr/bin/env python3
"""Write jobs-midas.json: MIDAS's six configurations again, seeds 0-4.

    python3 benchmark/seeds/make_jobs_midas.py   # writes benchmark/seeds/jobs-midas.json

validation/seed_check.py over Phase A found MIDAS's seeds 0 and 1 identical in
all six configurations: the driver called srand(seed), and glibc reads
srand(0) as srand(1). It now calls srand(seed + 1). This reruns the three
cores on DARPA and ISCX at seeds 0-4, each job alone on its node as in
Phase A-2 (MIDAS has no GPU code; the reservation only isolates it). Seed 0 is
srand(1), the sequence Phase A's seeds 0 and 1 drew, so its scores must equal
theirs bit for bit.
"""
import json
from pathlib import Path

jobs = []
for core in ("filtering", "relational", "normal"):
    for d in ("anograph_iscx", "anograph_darpa"):
        for s in range(5):
            jobs.append({"method": "midas", "dataset": d, "label": "seeds-midas",
                         "params": {"CORE": core, "SEED": s}, "gpu": True})
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs-midas.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} jobs -> {out}")
