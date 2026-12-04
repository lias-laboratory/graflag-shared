#!/usr/bin/env python3
"""Write jobs.json: the four reference detectors under the benchmark protocol.

    python3 benchmark/baselines/make_jobs.py   # writes benchmark/baselines/jobs.json

methods/baselines (random, degree, Isolation Forest, LOF) on the eight static
graphs at seeds 0-4, and on the six generated graphs at seed 0 for the cost
table, as PROTOCOL.md's "Reference detectors" fixes it. Every job is a CPU
run with "exclusive": true (graflag run --no-gpu --exclusive), one run per
node without holding a GPU.

The campaign runs with --workers 4 on three nodes, so a fourth exclusive
run has no node to go to. Fixed in advance as the live check of --exclusive:
in the collected records no run overlaps another on its node, and runs do
wait queued. Flickr first: LOF over its 12,047 features is the longest.
"""
import json
from pathlib import Path

STATIC = ["bond_inj_flickr", "bond_inj_amazon", "bond_reddit", "bond_weibo",
          "bond_inj_cora", "bond_enron", "bond_disney", "bond_books"]
GENERATED = ["bond_gen_10000", "bond_gen_5000", "bond_gen_time", "bond_gen_1000",
             "bond_gen_500", "bond_gen_100"]
DETECTORS = ("lof", "iforest", "degree", "random")

jobs = [{"method": "baselines", "dataset": d, "label": "baselines", "gpu": False, "exclusive": True,
         "params": {"DETECTOR": det, "SEED": s}}
        for d in STATIC for det in DETECTORS for s in range(5)]
jobs += [{"method": "baselines", "dataset": d, "label": "baselines", "gpu": False, "exclusive": True,
          "params": {"DETECTOR": det, "SEED": 0}}
         for d in GENERATED for det in DETECTORS]
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
