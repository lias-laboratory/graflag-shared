#!/usr/bin/env python3
"""Write jobs.json for benchmark phase A-2: Phase A's runs that need a node to themselves.

    python3 benchmark/phase_a2/make_jobs.py   # writes benchmark/phase_a2/jobs.json

Phase A ran CPU jobs without reserving anything, so the scheduler sometimes put
two of them on one node, and they slowed each other by up to x118 (GAD-NR on
Disney). Their scores are unaffected, but their run times, and the time-outs of
GAD-NR and SCAN, are not usable as measured. Phase A-2 runs every job alone on
its node: each one reserves the node's single GPU, as a GPU job does, so a node
never holds two. CPU methods still compute on the CPU: GAD-NR, DMGD and F-FADE
keep _GPU=-1 from their .env (device() and PyGOD read -1 as CPU), and SCAN,
MIDAS and AnoGraph contain no GPU code. The first six jobs repeat Phase A runs
of small pairs, so their scores can be compared bit for bit with Phase A's
before the rest is trusted.

Four groups, each under its own label so its seeds share a skip decision only
with each other:

* a2-alone / a2-alone-cost: every Phase A configuration of the six CPU methods
  (real graphs and streams at seeds 0-4, the gen graphs at seed 0);
* a2-oom-alone: the GPU methods' pairs whose first seed ran out of host memory
  in Phase A, where the placement records cannot show whether another job
  shared the node. Alone, an out-of-memory result either stands or goes;
* a2-oom-cpu: the pairs whose first seed ran out of the 15 GB GPU, once more on
  the CPU with the node's 98 GB of RAM (_GPU=-1). The benchmark's main tables
  report these pairs as out of GPU memory; this label is a supplementary table
  saying whether the method can run at all with more memory.

Same rules as Phase A: method defaults, 4 h of running time per run
(campaign.py --timeout-s 14400), and a pair whose first seed runs out of time
or memory records its other seeds as skipped.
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
CPU_STATIC = ["bond_dmgd", "bond_gadnr", "bond_scan"]
VARIANTS = {"midas": [{"CORE": c} for c in ("normal", "relational", "filtering")],
            "anograph": [{"ALGORITHM": a} for a in ("anograph", "anographk", "anoedgeg", "anoedgel")],
            "f_fade": [{}]}

# From Phase A's records (2026-11-26 to 28): first seeds that ran out of memory.
# DMGD's two host-memory pairs are CPU jobs, already in a2-alone.
HOST_OOM_GPU = [("bond_guide", d) for d in ("bond_enron", "bond_inj_amazon", "bond_inj_flickr",
                                             "bond_reddit", "bond_weibo")] + \
               [("bond_one", "bond_inj_flickr"), ("bond_card", "bond_inj_flickr")]
GPU_OOM = [("bond_gaan", d) for d in ("bond_enron", "bond_inj_amazon", "bond_inj_flickr",
                                       "bond_reddit", "bond_weibo", "bond_gen_10000")] + \
          [(m, "bond_inj_flickr") for m in ("bond_adone", "bond_anomalous", "bond_anomalydae",
                                            "bond_conad", "bond_dominant", "bond_done",
                                            "bond_radar")] + \
          [("bond_card", "bond_inj_amazon")]

# Small pairs whose Phase A seed-0 run completed: run first, compared bit for bit.
SMOKE = [("bond_gadnr", "bond_disney", {}), ("bond_dmgd", "bond_books", {}),
         ("bond_scan", "bond_disney", {}), ("midas", "anograph_iscx", {"CORE": "normal"}),
         ("anograph", "anograph_iscx", {"ALGORITHM": "anograph"}), ("f_fade", "anograph_iscx", {})]


def supported(method):
    env = (ROOT / "methods" / method / ".env").read_text()
    m = re.search(r"^SUPPORTED_DATASETS=(.*)$", env, re.M)
    pats = [p.strip() for p in m.group(1).split(",")] if m else ["*"]
    return lambda d: any(fnmatch.fnmatch(d, p) for p in pats)


def job(method, dataset, seed, label, extra=None):
    # gpu=True reserves the node's GPU: that is what keeps the job alone on it.
    return {"method": method, "dataset": dataset, "label": label,
            "params": dict(extra or {}, SEED=seed), "gpu": True}


jobs = []
for m in CPU_STATIC:
    ok = supported(m)
    jobs += [job(m, d, s, "a2-alone") for d in REAL if ok(d) for s in SEEDS]
    jobs += [job(m, d, 0, "a2-alone-cost") for d in SYNTH if ok(d)]
for m, variants in VARIANTS.items():
    ok = supported(m)
    jobs += [job(m, d, s, "a2-alone", v) for v in variants for d in STREAMS if ok(d) for s in SEEDS]
for m, d in HOST_OOM_GPU:
    jobs += [job(m, d, s, "a2-oom-alone") for s in SEEDS]
for m, d in GPU_OOM:
    seeds = [0] if d in SYNTH else SEEDS
    jobs += [job(m, d, s, "a2-oom-cpu", {"GPU": -1}) for s in seeds]

# The smoke pairs' seed-0 jobs go to the front (campaign.py keeps list order,
# apart from running every pair's first seed before its other seeds).
for m, d, v in reversed(SMOKE):
    want = dict(v, SEED=0)
    i = next(i for i, j in enumerate(jobs)
             if j["method"] == m and j["dataset"] == d and j["params"] == want)
    jobs.insert(0, jobs.pop(i))

keys = [(j["method"], j["dataset"], j["label"], json.dumps(j["params"], sort_keys=True)) for j in jobs]
assert len(keys) == len(set(keys)), "duplicate job"
out = Path(__file__).with_name("jobs.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
by = {}
for j in jobs:
    by[j["label"]] = by.get(j["label"], 0) + 1
print(f"[OK] {len(jobs)} jobs -> {out}")
print("     " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
