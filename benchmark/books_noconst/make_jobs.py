#!/usr/bin/env python3
"""Write jobs.json: every Books detector again, on Books without its constant feature.

    python3 benchmark/books_noconst/make_jobs.py   # writes benchmark/books_noconst/jobs.json

Column 15 of bond_books' features is 193,978 on every node. It made TAM's
Books scores rounding (methods/tam/README.md), and several other methods
publish heavily tied scores there. A constant column carries no information
about any node, so this campaign reruns each static node method that scored
bond_books in the main tables on datasets/bond_books_noconst, which drops that
column and nothing else, under the same configuration, device and seeds.
diffgad and ada_gad are left out: they list their graphs by name and load
them their own way.

Fixed in advance:
* Every completed run must pass graflag verify.
* Per method, compared with its bond_books runs at the same seeds: the AUROC
  mean, the number of distinct score values, and the rank correlation of the
  two score vectors seed by seed.
* A method is "affected" when its five-seed mean AUROC moves by more than
  twice the larger of the two seed standard deviations, or by more than
  0.01 when both are 0.
* The main tables keep bond_books as published; this is a sensitivity check,
  reported beside them.

Each run alone on its node (--exclusive). The GPU flag is the one the main
tables' bond_books runs used. Longest methods first, so that the campaign
ends on short runs.
"""
import json
from pathlib import Path

DATASET = "bond_books_noconst"
# (method, params, gpu): the configurations behind the main tables' bond_books
# cells, longest median run first (from those runs).
CONFIGS = [
    ("bond_card", {}, True), ("bond_cola", {}, True), ("bond_adone", {}, True),
    ("bond_guide", {}, True), ("tam", {}, True), ("bond_gadnr", {}, True),
    ("prem", {}, True), ("gadam", {}, True), ("bond_anomalous", {}, True),
    ("bond_conad", {}, True), ("bond_dmgd", {}, True), ("bond_scan", {}, True),
    ("bond_done", {}, True), ("bond_gaan", {}, True), ("bond_dominant", {}, True),
    ("bond_one", {}, True), ("bond_anomalydae", {}, True), ("bond_radar", {}, True),
    ("bond_gae", {}, True), ("bond_ocgnn", {}, True),
    ("baselines", {"DETECTOR": "degree"}, False), ("baselines", {"DETECTOR": "random"}, False),
    ("baselines", {"DETECTOR": "iforest"}, False), ("baselines", {"DETECTOR": "lof"}, False),
]
jobs = [{"method": m, "dataset": DATASET, "label": "books-noconst", "params": {**p, "SEED": s},
         "gpu": gpu, "exclusive": True, "build": False}
        for m, p, gpu in CONFIGS for s in range(5)]
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {len(jobs)} runs -> {out}")
