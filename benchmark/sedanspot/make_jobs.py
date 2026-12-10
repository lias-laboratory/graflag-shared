#!/usr/bin/env python3
"""Write jobs.json: SedanSpot (ICDM 2018) on the two edge streams, seeds 0-4.

    python3 benchmark/sedanspot/make_jobs.py   # writes benchmark/sedanspot/jobs.json

A new stream detector for the dynamic track (opt-streams), at the paper's
setting (methods/sedanspot/.env: 100 walks, restart 0.15, sample 10K). 10
runs, each alone on its node (--exclusive, no GPU), on the image the first job
builds. Label "sedanspot", which fills the main stream tables like any other
method's runs (benchmark/tables.py PRIORITY).

Fixed in advance:

* Every run must complete and pass graflag verify; a run that does not is
  reported as what it is (PROTOCOL.md), never rerun until it passes.
* validation/seed_check.py over the log decides whether the seed reaches the
  scores. Expected, from the local check (methods/sedanspot/README.md): five
  distinct vectors per dataset, since srand(seed + 1) drives the reservoir
  and the walk steps though not the walk lengths.
* Reported: AUROC and AUPRC mean and standard deviation over the five seeds,
  beside the other stream detectors, and the run time and peak memory.
"""
import json
from pathlib import Path

jobs = [{"method": "sedanspot", "dataset": d, "label": "sedanspot", "params": {"SEED": s},
         "gpu": False, "exclusive": True, "build": False}
        for d in ("anograph_iscx", "anograph_darpa") for s in range(5)]
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
