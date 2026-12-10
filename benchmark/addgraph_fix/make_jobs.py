#!/usr/bin/env python3
"""Write jobs.json: AddGraph after its adjacency fix, on the four snapshot graphs, seeds 0-4.

    python3 benchmark/addgraph_fix/make_jobs.py   # writes benchmark/addgraph_fix/jobs.json

The *_snapshot files leave the injected test edges out of the snapshot
adjacency, and AddGraph embeds the snapshot that holds the edge it scores, so
it could tell an anomaly by its absence (methods/addgraph/README.md). Its
load_data() now puts them in. These are gates 2 to 4 for the fixed method:
15 runs, each alone on its node with a GPU, on the image the first job
builds. btc_otc_snapshot is left out: its raw file is not on the cluster's
share, and building it there would download it. Label "addgraph-fix". The snapshot track is not in the main tables
before Phase B, so nothing here enters them.

Fixed in advance:

* Every run must complete and pass graflag verify, and its summary must
  record injected_entries_added_to_adjacency > 0 (every one of these graphs
  injects test edges that the stored adjacency lacks).
* Reported per graph: AUROC and AUPRC mean and sd over seeds 0-4, run time,
  peak memory. On uci_snapshot the local check gave 0.80 to 0.82 (seeds 0-2)
  against 0.82 to 0.85 before the fix; the old cluster run gave 0.8355.
* validation/seed_check.py says whether the seeds give distinct vectors.
"""
import json
from pathlib import Path

DATASETS = ("uci_snapshot", "btc_alpha_snapshot", "email_snapshot")
jobs = [{"method": "addgraph", "dataset": d, "label": "addgraph-fix", "params": {"SEED": s},
         "gpu": True, "exclusive": True, "build": False}
        for d in DATASETS for s in range(5)]
jobs[0]["build"] = True
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
