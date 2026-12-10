#!/usr/bin/env python3
"""Write jobs.json: TAM (NeurIPS 2023) on the eight static node graphs.

    python3 benchmark/tam/make_jobs.py   # writes benchmark/tam/jobs.json

The third recent static detector of opt-static-recent, beside PREM and GADAM
(benchmark/static_recent), under the same rules and the same label, so its
runs fill the same table: the README's setting on every graph (K = 4
truncations, T = 3 models, lambda 0; methods/tam/README.md), nothing selected
on labels, every node scored. Each run reserves its node's GPU and runs alone
(--exclusive). 40 runs, plus 3 same-seed repeats on Cora (label "gpu-repeat",
as in benchmark/gpu_repeat), since TAM trains on the GPU.

Fixed in advance:
* Every completed run must pass graflag verify (the published scores against
  the AUC train.py printed for them).
* bond_inj_flickr is expected to be refused as out of memory: TAM's dense
  matrices need at least 148 GiB of GPU memory there, and the script raises
  torch's OutOfMemoryError before allocating them. campaign.py then skips
  its other seeds.
* validation/seed_check.py decides whether the seed reaches the scores
  (seed.patch restores upstream's commented-out seeding); expected: five
  distinct vectors per graph.
* Reported: AUROC and AUPRC mean and standard deviation over the five seeds,
  beside the other static node methods.
"""
import json
from pathlib import Path

# Flickr first (refused at once), then the largest graphs.
GRAPHS = ["bond_inj_flickr", "bond_enron", "bond_reddit", "bond_inj_amazon", "bond_weibo",
          "bond_inj_cora", "bond_books", "bond_disney"]
jobs = [{"method": "tam", "dataset": d, "label": "static-recent", "params": {"SEED": s},
         "gpu": True, "exclusive": True, "build": False} for d in GRAPHS for s in range(5)]
jobs[0]["build"] = True
jobs.append({"method": "tam", "dataset": "bond_inj_cora", "label": "gpu-repeat", "params": {"SEED": 0},
             "gpu": True, "exclusive": True, "build": False, "repeat": 3})
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j.get('repeat', 1) for j in jobs)} runs -> {out}")
