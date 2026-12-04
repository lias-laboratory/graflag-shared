#!/usr/bin/env python3
"""Write jobs.json for GUIDE on the generated graphs, with bond_base patched.

    python3 benchmark/guide_patched/make_jobs.py   # writes benchmark/guide_patched/jobs.json

PyGOD's GUIDE failed on all five generated graphs in Phase A because its motif
count drops isolated nodes (methods/bond_guide/README.md). bond_base now
carries images/bond_base/patches/0001-guide-isolated-nodes.patch, in a layer
after every install, so the rebuild reuses the cached torch and PyG layers;
that is checked by comparing the new image's layers with the old one's before
this runs.

Jobs, at Phase A's configuration (defaults, GPU, 4 h, seed 0 on a gen graph):
* GUIDE on bond_gen_500, 1000, 5000, 10000 and bond_gen_time (guide-patched-cost);
* two checks against Phase A at seed 0 on bond_inj_cora (guide-patched-check):
  GUIDE, whose motif matrix the patch leaves unchanged on a graph without
  isolated nodes, and DOMINANT, which the patch does not touch at all.
"""
import json
from pathlib import Path


def job(method, dataset, label, **more):
    return dict({"method": method, "dataset": dataset, "label": label,
                 "params": {"SEED": 0}, "gpu": True}, **more)


jobs = [job("bond_guide", "bond_inj_cora", "guide-patched-check", build=True),
        job("bond_dominant", "bond_inj_cora", "guide-patched-check")]
jobs += [job("bond_guide", d, "guide-patched-cost")
         for d in ("bond_gen_500", "bond_gen_1000", "bond_gen_5000", "bond_gen_10000", "bond_gen_time")]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} jobs -> {out}")
