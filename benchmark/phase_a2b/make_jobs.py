#!/usr/bin/env python3
"""Write jobs.json for benchmark phase A-2b: Phase A's GPU time-outs that shared their node.

    python3 benchmark/phase_a2b/make_jobs.py   # writes benchmark/phase_a2b/jobs.json

Phase A had seven GPU-method pairs whose first seed ran out of time. Its
placement records show that five of them had their node to themselves, so their
time-outs are the methods' own. Two shared part of their run with CPU jobs,
which reserved nothing and slowed the jobs beside them (Phase A-2: GAD-NR ran
x66 slower, median): ADA-GAD on Enron (65% of its run, beside SCAN) and CARD on
gen_10000 (41%, beside DMGD and GAD-NR). Phase A-2b runs them again with no
other job on the cluster, so each has its node to itself.

The configurations are Phase A's: method defaults, seeds 0-4 on a real graph
and seed 0 on a gen graph, 4 h of running time (campaign.py --timeout-s 14400),
and a pair whose first seed runs out of time or memory records its other seeds
as skipped.
"""
import json
from pathlib import Path


def job(method, dataset, seed, label):
    return {"method": method, "dataset": dataset, "label": label,
            "params": {"SEED": seed}, "gpu": True}


jobs = [job("bond_card", "bond_gen_10000", 0, "a2b-alone-cost")]
jobs += [job("ada_gad", "bond_enron", s, "a2b-alone") for s in range(5)]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} jobs -> {out}")
