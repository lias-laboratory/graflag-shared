#!/usr/bin/env python3
"""Write jobs.json: DiffGAD's label-free configuration under the protocol.

    python3 benchmark/label_free/make_jobs.py   # writes benchmark/label_free/jobs.json

DiffGAD publishes the timestep whose AUC against the test labels is highest
(methods/diffgad/README.md). _SELECT=mean_over_timesteps publishes the mean
of its 500 per-timestep scores instead, looking at no label; each run also
records what upstream's rule would have picked in the same trial, so the
selection gain is measured on one training. PROTOCOL.md ("Methods that select
on test labels") makes this the DiffGAD row of the rank tests.

The five graphs DiffGAD ships configs for, seeds 0-4, each run alone on its
node with its GPU. Weibo timed out at 4 h in Phase A with the same
computation, so it goes first; if its first seed times out again, the
campaign skips its other seeds. The first job rebuilds the image, whose patch
now also keeps the per-timestep AUCs and the mean scores.
"""
import json
from pathlib import Path

DATASETS = ["bond_weibo", "bond_reddit", "bond_enron", "bond_books", "bond_disney"]
jobs = [{"method": "diffgad", "dataset": d, "label": "label-free", "gpu": True,
         "params": {"SELECT": "mean_over_timesteps", "SEED": s}}
        for s in range(5) for d in DATASETS]
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
