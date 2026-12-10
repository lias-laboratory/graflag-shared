#!/usr/bin/env python3
"""Write jobs.json: PENminer (KDD 2020) on the two edge streams, seeds 0-4.

    python3 benchmark/penminer/make_jobs.py   # writes benchmark/penminer/jobs.json

A second new stream detector for the dynamic track (opt-streams), at the
paper's anomaly-detection setting (methods/penminer/.env: sPENminer, k_max 1,
ID view, alpha 1, beta 0.2, gamma 10, 10 trees of 256 leaves). 10 runs, each
alone on its node (--exclusive, no GPU), on the image the first job builds.
Pure Python at about 700 edges per second: DARPA took 1.8 h locally, inside
the 4 h budget. Label "penminer", which fills the main stream tables
(benchmark/tables.py PRIORITY).

Fixed in advance:

* Every run must complete and pass graflag verify; a run that does not is
  reported as what it is (PROTOCOL.md), never rerun until it passes.
* A run whose summary records recursion errors caught by upstream is
  reported with that count beside its score.
* validation/seed_check.py over the log decides whether the seed reaches the
  scores. Expected: five distinct vectors per dataset.
* Reported: AUROC and AUPRC mean and standard deviation over the five seeds,
  beside the other stream detectors, and the run time and peak memory.
"""
import json
from pathlib import Path

jobs = [{"method": "penminer", "dataset": d, "label": "penminer", "params": {"SEED": s},
         "gpu": False, "exclusive": True, "build": False}
        for d in ("anograph_darpa", "anograph_iscx") for s in range(5)]
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
