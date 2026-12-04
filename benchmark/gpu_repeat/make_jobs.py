#!/usr/bin/env python3
"""Write jobs.json: every static-node method three times at seed 0.

    python3 benchmark/gpu_repeat/make_jobs.py   # writes benchmark/gpu_repeat/jobs.json

Phase A ran each configuration once per seed, and its only same-seed pairs
came from Phase A-2's CPU reruns, so no GPU method was ever repeated at one
seed. RARE's repeats (benchmark/rare_repeat) then showed a GPU method whose
runs at one seed differ, and PyG's CUDA scatter kernels, which the PyGOD
detectors use, do not add in a fixed order either. PROTOCOL.md requires a
same-seed repeat of every method suspected of run-to-run variation; this is
it for the static-node track.

Each method runs 3 times at seed 0 on one graph it supports: Cora for the 17
PyGOD detectors and ADA-GAD, Reddit for HUGE-GAD, Disney for DiffGAD (its
cheapest graph). Each job reserves its node's GPU, so it runs alone.
validation/seed_check.py then lists the methods whose three runs differ.
"""
import json
from pathlib import Path

BOND = ["adone", "anomalous", "anomalydae", "card", "cola", "conad", "dmgd",
        "dominant", "done", "gaan", "gadnr", "gae", "guide", "ocgnn", "one",
        "radar", "scan"]
pairs = [(f"bond_{m}", "bond_inj_cora") for m in BOND]
pairs += [("ada_gad", "bond_inj_cora"), ("huge_gad", "bond_reddit"), ("diffgad", "bond_disney")]
# The longest first, so the three workers finish together.
LONG = {"bond_card": 0, "diffgad": 1, "bond_guide": 2, "ada_gad": 3, "bond_gadnr": 4}
pairs.sort(key=lambda p: LONG.get(p[0], 9))
jobs = [{"method": m, "dataset": d, "label": "gpu-repeat", "params": {"SEED": 0},
         "gpu": True, "repeat": 3} for m, d in pairs]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j['repeat'] for j in jobs)} runs -> {out}")
