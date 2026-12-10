#!/usr/bin/env python3
"""Write jobs.json: two recent static node detectors under the protocol.

    python3 benchmark/static_recent/make_jobs.py   # writes benchmark/static_recent/jobs.json

PREM (ICDM 2023) and GADAM (ICLR 2024), added 2026-12-04 for opt-static-recent:
PyGOD's detectors stop around 2022. Both run the authors' code at its own
defaults (methods/prem, methods/gadam), select nothing on labels, and score
every node. 80 runs, plus 6 repeats: the eight static graphs, seeds 0-4, each method's runs
alone on a node with its GPU (--exclusive as well, so no CPU run lands beside
one). Flickr goes first for each method: PREM builds a dense 89,250 x 89,250
identity there (32 GB), and if the first seed runs out of memory the campaign
skips the other four rather than repeating it. The first job of each method
builds its image. Label "static-recent", which fills the main tables
(benchmark/tables.py PRIORITY).

Fixed in advance:

* Every run must complete and pass graflag verify; a run that does not is
  reported as what it is (PROTOCOL.md), never rerun until it passes.
* validation/seed_check.py over the log decides whether the seed reaches the
  scores. Expected: five distinct vectors per graph for both methods (locally,
  PREM's seed 0 run twice gave one vector and seed 1 another).
* Same-seed repeats (PROTOCOL.md, "One seed gives one result"): each method
  3 more times at seed 0 on Cora, label "gpu-repeat" like
  benchmark/gpu_repeat, so they stay out of the main cells. Locally GADAM's
  two seed-0 runs on Books differed on the GPU (AUROC 0.5929, 0.5992) and
  were identical on the CPU, so its repeats are expected to differ, and are
  then reported beside its seed spread; PREM's were identical.
* Reported: AUROC and AUPRC mean and standard deviation over the five seeds,
  beside the other static node methods, and the run time and peak memory;
  both enter the rank tests over the graphs they finish.
"""
import json
from pathlib import Path

DATASETS = ["bond_inj_flickr", "bond_inj_amazon", "bond_reddit", "bond_weibo",
            "bond_inj_cora", "bond_enron", "bond_disney", "bond_books"]
jobs = []
for method in ("prem", "gadam"):
    first = len(jobs)
    jobs += [{"method": method, "dataset": d, "label": "static-recent", "params": {"SEED": s},
              "gpu": True, "exclusive": True, "build": False}
             for d in DATASETS for s in range(5)]
    jobs[first]["build"] = True
jobs += [{"method": m, "dataset": "bond_inj_cora", "label": "gpu-repeat", "params": {"SEED": 0},
          "gpu": True, "exclusive": True, "build": False, "repeat": 3} for m in ("prem", "gadam")]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j.get('repeat', 1) for j in jobs)} runs -> {out}")
