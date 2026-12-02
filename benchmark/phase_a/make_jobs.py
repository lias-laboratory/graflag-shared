#!/usr/bin/env python3
"""Write jobs.json for benchmark phase A: the runs whose data is already final.

    python3 benchmark/phase_a/make_jobs.py   # writes benchmark/phase_a/jobs.json

Phase A covers only datasets every method concerned already reads in the same
form, so no run here is invalidated by the canonical-dataset work:

* static node detection on the BOND datasets (17 PyGOD detectors, ADA-GAD,
  DiffGAD, RARE, HUGE-GAD where their SUPPORTED_DATASETS allow it);
* the edge-stream detectors on DARPA and ISCX, including the published variants
  their integrations already expose (MIDAS's three cores, AnoGraph's four
  algorithms).

Every pair runs at the method's defaults with seeds 0-4. The six synthetic
gen_* graphs are a cost study and get seed 0 only. Device: the GPU wherever the
method supports one. Run with campaign.py --timeout-s 14400 (4 h of running
time; queueing for a GPU does not count).
"""
import fnmatch
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(5)
REAL = ["bond_books", "bond_disney", "bond_enron", "bond_inj_amazon", "bond_inj_cora",
        "bond_inj_flickr", "bond_reddit", "bond_weibo"]
SYNTH = ["bond_gen_100", "bond_gen_500", "bond_gen_1000", "bond_gen_5000", "bond_gen_10000",
         "bond_gen_time"]
STREAMS = ["anograph_darpa", "anograph_iscx"]
CPU = {"bond_dmgd", "bond_gadnr", "bond_scan", "midas", "f_fade", "anograph"}
VARIANTS = {"midas": [{"CORE": c} for c in ("normal", "relational", "filtering")],
            "anograph": [{"ALGORITHM": a} for a in ("anograph", "anographk", "anoedgeg", "anoedgel")],
            "f_fade": [{}]}
STATIC = sorted(p.name for p in (ROOT / "methods").glob("bond_*")) + ["ada_gad", "diffgad", "rare", "huge_gad"]
# Images rebuilt once, by their first job, before phase A: their graflag_runner
# predates the one on the share (checked file by file against the registry
# layers on 2026-11-26). The difference is only that the newer runner records
# the node a run executed on, which phase A needs to attribute its timings.
# Every other image's libraries and scripts are byte-identical to the share.
REBUILD = ["midas", "f_fade", "rare"]


def supported(method):
    env = (ROOT / "methods" / method / ".env").read_text()
    m = re.search(r"^SUPPORTED_DATASETS=(.*)$", env, re.M)
    pats = [p.strip() for p in m.group(1).split(",")] if m else ["*"]
    return lambda d: any(fnmatch.fnmatch(d, p) for p in pats)


def job(method, dataset, seed, extra=None, label="phase-a"):
    return {"method": method, "dataset": dataset, "label": label,
            "params": dict(extra or {}, SEED=seed), "gpu": method not in CPU}


jobs = []
for m in STATIC:
    ok = supported(m)
    jobs += [job(m, d, s) for d in REAL if ok(d) for s in SEEDS]
    jobs += [job(m, d, 0, label="phase-a-cost") for d in SYNTH if ok(d)]
for m, variants in VARIANTS.items():
    ok = supported(m)
    jobs += [job(m, d, s, v) for v in variants for d in STREAMS if ok(d) for s in SEEDS]

# One build per image, moved to the front so a failed build shows at the start.
# campaign.py lets the other jobs of that image wait for it, and --resume does
# not rebuild once that job is recorded.
for m in REBUILD:
    i = next(i for i, j in enumerate(jobs) if j["method"] == m)
    jobs.insert(0, dict(jobs.pop(i), build=True))

out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
by = {}
for j in jobs:
    by[j["method"]] = by.get(j["method"], 0) + 1
print(f"[OK] {len(jobs)} jobs -> {out}")
print("     " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
