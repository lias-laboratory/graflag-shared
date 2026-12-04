#!/usr/bin/env python3
"""Write jobs.json for RARE's same-seed repeats on Cora.

    python3 benchmark/rare_repeat/make_jobs.py   # writes benchmark/rare_repeat/jobs.json

In Phase A, RARE on bond_inj_cora verified no pattern and failed loudly at
seeds 0, 1 and 3, and passed at seeds 2 and 4; before it, the same image's
predecessor at seed 42 verified 64 patterns (AUROC 0.957) and the rebuilt one
60 (0.929). RARE thresholds counts of mined patterns and trains on the GPU,
whose kernels are not bit-deterministic, so either the seed decides whether a
run gives a result, or run-to-run variation does and the seed is incidental.

Three repeats at each of three seeds tell them apart: 42 (the 64 against 60),
0 (failed) and 2 (passed). If a seed's repeats disagree, pass or fail is
variation, and the protocol needs repeats at one seed as well as across seeds.
If every seed's repeats agree with each other and with Phase A, the seed
decides. GPU, each job alone on its node, the image Phase A ran (no rebuild).
Run with campaign.py --timeout-s 14400.
"""
import json
from pathlib import Path

jobs = [{"method": "rare", "dataset": "bond_inj_cora", "label": "rare-repeat",
         "params": {"SEED": s}, "gpu": True, "repeat": 3} for s in (42, 0, 2)]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j['repeat'] for j in jobs)} runs -> {out}")
