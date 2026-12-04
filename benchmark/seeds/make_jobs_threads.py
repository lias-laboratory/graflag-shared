#!/usr/bin/env python3
"""Write jobs-threads.json: F-FADE again, single-threaded (_THREADS=1).

    python3 benchmark/seeds/make_jobs_threads.py   # writes benchmark/seeds/jobs-threads.json

The seeded rerun (jobs.json) showed that a seed fixes F-FADE's random draws
but not its run: torch's 20 CPU threads add in no fixed order, and on one node
three runs at seed 0 gave three AUCs, while one thread gave three identical
runs. F-FADE now defaults to _THREADS=1. This reruns its ten configurations
(DARPA and ISCX, seeds 0-4) with the rebuilt image.

The first three jobs are ISCX at seed 0, so that they run at the same time:
each reserves its node's GPU, so three at once are on three different nodes,
and their scores must be byte-identical for a seed to reproduce a run across
the cluster, not only on one node.
"""
import json
from pathlib import Path


def job(dataset, seed, label="seeds-1thread", **more):
    return dict({"method": "f_fade", "dataset": dataset, "label": label,
                 "params": {"SEED": seed}, "gpu": True}, **more)


jobs = [job("anograph_iscx", 0, build=True),
        job("anograph_iscx", 0, label="seeds-1thread-repeat", repeat=2)]
jobs += [job(d, s) for d in ("anograph_iscx", "anograph_darpa") for s in range(5)
         if (d, s) != ("anograph_iscx", 0)]
out = Path(__file__).with_name("jobs-threads.json")
out.write_text(json.dumps(jobs, indent=1) + "\n")
print(f"[OK] {sum(j.get('repeat', 1) for j in jobs)} runs -> {out}")
