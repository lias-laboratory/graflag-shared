#!/usr/bin/env python3
"""Write jobs.json: RARE evaluated against every anomaly, as the other methods are.

    python3 benchmark/rare_labels/make_jobs.py   # writes benchmark/rare_labels/jobs.json

RARE's default _TASK=struct-anomaly evaluates against bit 1 of PyGOD's y, the
structural anomalies only (70 of Cora's 138); every other static-node method
is evaluated against any non-zero y. PROTOCOL.md ("Data and splits") makes
the full labels the main tables' rule, so RARE runs again with
_TASK=all-anomaly. At the pinned commit the labels reach RARE's logs and
evaluation but not its search: the neighbourhoods it samples around the true
anomalies are embedded and never read, and the Python RNG they consume is
reseeded before the beam search. Its scores should therefore not depend on
_TASK beyond RARE's own run-to-run variation on the GPU. Fixed in advance:
these runs fill the RARE row of the main tables; the Phase A runs become the
unranked "RARE (structural only)" row.

The three graphs RARE ships configurations for, seeds 0-4, longest first.
"""
import json
from pathlib import Path

DATASETS = ["bond_inj_amazon", "bond_inj_flickr", "bond_inj_cora"]
jobs = [{"method": "rare", "dataset": d, "label": "rare-all-labels", "gpu": True,
         "params": {"TASK": "all-anomaly", "SEED": s}}
        for d in DATASETS for s in range(5)]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
