#!/usr/bin/env python3
"""Write the snapshot track's job lists.

    python3 benchmark/snapshot_track/make_jobs.py   # writes smoke.json and campaign-1.json
    python3 benchmark/snapshot_track/make_jobs.py campaign-2a BUILDS.json   # or campaign-2b
    python3 benchmark/snapshot_track/make_jobs.py smoke-3
    python3 benchmark/snapshot_track/make_jobs.py campaign-3

Phase B's shared input (datasets/SNAPSHOT_TRACK.md) is read by TADDY,
StrGNN, AddGraph, DynWalk, GADY and GeneralDyG through adapters checked by
unit tests and, for AddGraph and DynWalk, by local runs on snap_uci_inj10.

smoke.json: gates 2 to 4 for each adapter, one run per method at seed 0,
each building its image from the share (synced from one commit first, by
the private after.sh) and alone on its node. Label "track-smoke".
GeneralDyG's upstream code takes btc_alpha and btc_otc only, so it runs on
snap_btc_alpha_inj10; the five others on snap_uci_inj10. The first stage
(2026-12-05) shipped the code of TADDY, StrGNN, AddGraph and DynWalk, and
those four passed; GADY and GeneralDyG were refused at startup by the share's
older code and run in a second stage once their adapters are committed.

Fixed in advance, for every smoke run:

* it completes and graflag verify reports 0 failed;
* its summary says scored_split "test", and it publishes every edge of the
  test part, no more: on snap_uci_inj10 7,521 scores of which 683 are
  anomalies (6,838 normal, 683 injected), on snap_btc_alpha_inj10 7,836 of
  which 712;
* reported: AUROC, AUPRC, run time, peak memory.

campaign-1.json (decided 2026-12-06, after the first smoke stage and before
any campaign run): the four methods that passed it, TADDY, StrGNN, AddGraph
and DynWalk, on all 12 track datasets, seeds 0 to 4, at their .env defaults:
240 runs, label "track". The data seed is 0 for every run (the track is one
fixed copy); the seed is the method's. TADDY, StrGNN and AddGraph hold their
node's GPU, DynWalk runs on the CPU with --exclusive, so every run is alone
on its node. Each image is built once, by its method's first job, from the
share synced from one commit. Under benchmark/PROTOCOL.md: 4 h of running
time per run, and when a configuration's first seed runs out of time or
memory its other seeds are recorded as skipped. Longest expected first:
StrGNN, TADDY, AddGraph, DynWalk, and within each digg, btc_otc, btc_alpha,
uci, 10%, 5%, 1%. Rules:

* a run counts only if it completes, graflag verify reports 0 failed, its
  summary says scored_split "test", and it publishes exactly the test part
  (TEST_EDGES below, from each dataset's track.json); one that does not is
  reported with the check it failed, never with its AUROC;
* reported per method and dataset: AUROC (primary) and AUPRC, mean and sd
  over the seeds, Recall@k, run time and peak memory; out of time and out of
  memory as such; validation/seed_check.py on every configuration;
* ranks (Friedman, then Nemenyi) over the datasets every compared method
  finished, with each method's coverage beside them.

campaign-2a.json and campaign-2b.json (decided 2026-12-06, before any run
of either): GADY and GeneralDyG under campaign 1's rules, on the datasets
their upstream code takes -- GADY uci, btc_alpha and btc_otc, GeneralDyG
btc_alpha and btc_otc, each at 1, 5 and 10%, seeds 0 to 4. Both select what
they publish by the test labels, so under PROTOCOL.md ("Methods that select
on test labels"):

* 2a: GeneralDyG and GADY as published (SELECT=test_labels), label
  "track", each image built once by its method's first job.
* 2b, after 2a: their label-free configurations (SELECT=last_epoch: the
  configured epochs -- GeneralDyG 200, GADY 50 -- or as many as fit in
  TIME_BUDGET_S, with no early stopping, the last epoch completed
  published), label "track", on 2a's images. These are the configurations
  in the rank tests; the as-published rows are shown beside the ranks, not
  in them. TIME_BUDGET_S is the 4 h less MARGIN_S for scoring and writing
  the results, the same for every job; GeneralDyG charges a reused pickle's
  recorded build time to it itself. Added 2026-12-10, before any campaign
  run: check runs measured 131 to 136 s per GeneralDyG epoch on
  snap_btc_alpha_inj10, so its 200 epochs (about 7.4 h) would have timed out
  on every run (epoch_rule.TimeBudget in both methods).
* GeneralDyG's pickle (upstream's generator, about 2 h on btc_alpha) is a
  function of the dataset and the seed, and a run reuses one that exists.
  The 4 h budget covers the build for every run ("A preprocessing cache
  counts against the budget"): a job whose pickle exists when its stage is
  written gets timeout_s = 4 h minus that build's time, read from the
  builder's own log by pickle_builds.py. In 2a only snap_btc_alpha_inj10 at
  seed 0 has one (built by the smoke run); in 2b, every pickle 2a built.
* reported as in campaign 1, with GeneralDyG's selection gain on each 2b
  run's own training (label_selected_roc against its published AUROC) and
  each 2b run's pickle reuse stated.

smoke-3.json (decided 2026-12-11, before any cluster run of either method):
gates 2 to 4 and timings for the eight dyglib_* methods (one image,
images/dyglib, built by the first job) and NetWalk, whose campaign follows
campaign 2. Every run at seed 0, alone on its node, label "track-smoke";
the DyGLib runs hold their node's GPU, NetWalk runs on the CPU with
--exclusive. Every DyGLib run carries the time budget campaign 2b uses
(TIME_BUDGET_S = 4 h less MARGIN_S), which the campaign will use too.

* gates, 9 runs: each method on snap_uci_inj10 at its .env defaults
  (DyGLib 100 epochs, early stopping on validation link prediction after 20
  without gain);
* timings, 17 runs: each DyGLib model for two epochs (NUM_EPOCHS=2) on the
  largest graph of each regime, snap_reddit (organic) and snap_digg_inj10
  (injected), and NetWalk at its defaults on snap_digg_inj10. NetWalk takes
  repeated pairs nowhere, so it has no organic run.

Fixed in advance, for every run: it completes, graflag verify reports 0
failed, its summary says scored_split "test", and it publishes exactly the
test part (TEST_EDGES, ORGANIC_TEST); a run that reaches the 4 h limit is
reported as such, with how far it got. Reported: run time, peak memory, and
for DyGLib the seconds per epoch, the epochs completed and what ended
training. The AUROCs are not results (two epochs, one seed). The DyGLib and
NetWalk campaign (methods, datasets, seeds) is sized from these timings
alone, never from an AUROC, and fixed before any of its runs.

campaign-3.json (decided 2026-12-13 from smoke-3's timings alone, before any
of its runs): the eight DyGLib models on all 15 track datasets (the injected
regime's 12 and the organic regime's 3) and NetWalk on the injected
regime's 12, seeds 0 to 4, at their .env defaults -- DyGLib 100 epochs,
early stopping after 20 without validation gain, with smoke-3's
TIME_BUDGET_S -- 660 runs, label "track". Every run alone on its node; the
DyGLib runs hold the GPU, NetWalk runs on the CPU. No image is built: the
images smoke-3 built and passed (dyglib, netwalk) are run as the registry
holds them, so the campaign runs the code smoke-3 checked.

* Sizing, from smoke-3: seconds per epoch on snap_reddit from 90 (JODIE) to
  963 (CAWN), on snap_digg_inj10 from 19 to 113, and an epoch's time grows
  with a graph's training edges. At 100 epochs or the budget, whichever
  comes first, the DyGLib runs take at most about 620 run-hours (about 9
  days on three nodes), about 5 days if each stops where it stopped on
  snap_uci_inj10 (the other graphs' epochs scaled from snap_digg_inj10 and
  snap_reddit by their training edges). Twelve model and graph pairs of the organic regime reach
  the budget before 100 epochs (CAWN on snap_reddit after about 14); like
  every budget stop, each is reported with the epochs it completed.
* NetWalk on snap_digg_inj10 asked for 268 GiB for one dense matrix in
  smoke-3 and stopped with a MemoryError (a node has 98 GB): if its first
  seed does so again it is out of host memory and the rules skip its other
  seeds there.
* Rules as campaign 1's. Ranked within each regime: the injected regime with
  the methods ranked in campaigns 1 and 2, over the datasets all of them
  finished; the organic regime among the DyGLib models alone, the only
  methods that read repeated pairs.
* Order: longest expected first -- the organic graphs, then digg, btc_otc,
  btc_alpha, uci; within a graph the slowest model first; NetWalk last.
"""
import json
from pathlib import Path

# (test edges, injected edges) per dataset, from its track.json. benchmark/tables.py
# reads it too: a run that publishes anything else does not count.
TEST_EDGES = {
    "snap_uci_inj01": (6906, 68), "snap_uci_inj05": (7179, 341), "snap_uci_inj10": (7521, 683),
    "snap_btc_alpha_inj01": (7195, 71), "snap_btc_alpha_inj05": (7480, 356),
    "snap_btc_alpha_inj10": (7836, 712),
    "snap_btc_otc_inj01": (11606, 114), "snap_btc_otc_inj05": (12066, 574),
    "snap_btc_otc_inj10": (12641, 1149),
    "snap_digg_inj01": (43586, 431), "snap_digg_inj05": (45312, 2157), "snap_digg_inj10": (47470, 4315),
}
# (test interactions, labelled ones) per dataset of the organic regime, from its track.json
# (datasets/SNAPSHOT_TRACK.md). Kept apart from TEST_EDGES, which is the injected regime.
ORGANIC_TEST = {"snap_wikipedia": (78737, 104), "snap_mooc": (205874, 1824), "snap_reddit": (336223, 265)}
GRAPHS = ("digg", "btc_otc", "btc_alpha", "uci")       # largest first
RATES = ("10", "05", "01")

SMOKE = (("taddy", "snap_uci_inj10", True), ("strgnn", "snap_uci_inj10", True),
         ("addgraph", "snap_uci_inj10", True), ("dynwalk", "snap_uci_inj10", False),
         ("gady", "snap_uci_inj10", True), ("generaldyg", "snap_btc_alpha_inj10", True))  # (method, dataset, needs a GPU)
CAMPAIGN_1 = (("strgnn", True), ("taddy", True), ("addgraph", True), ("dynwalk", False))
BUDGET_S = 4 * 3600
MARGIN_S = 15 * 60      # of a label-free run's budget, kept for its final scoring and writing
GENERALDYG_GRAPHS = ("btc_otc", "btc_alpha")            # upstream's split_indices covers these two
GADY_GRAPHS = ("btc_otc", "btc_alpha", "uci")           # upstream's preparation covers these three
DYGLIB = ("dyglib_jodie", "dyglib_dyrep", "dyglib_tgn", "dyglib_tgat", "dyglib_cawn", "dyglib_tcl",
          "dyglib_graphmixer", "dyglib_dygformer")    # methods/DYGLIB.md; one image, images/dyglib


def smoke_jobs():
    return [{"method": m, "dataset": d, "label": "track-smoke", "params": {"SEED": 0},
             "gpu": gpu, "exclusive": True, "build": True}
            for m, d, gpu in SMOKE]


def campaign_jobs(methods):
    jobs = [{"method": m, "dataset": f"snap_{g}_inj{r}", "label": "track", "params": {"SEED": seed},
             "gpu": gpu, "exclusive": True, "build": True}
            for m, gpu in methods for g in GRAPHS for r in RATES for seed in range(5)]
    assert {j["dataset"] for j in jobs} == set(TEST_EDGES)
    return jobs


def campaign2_jobs(stage, builds):
    """Stage "a" or "b" of campaign 2; `builds` is pickle_builds.py's table."""
    def generaldyg(select, build):
        jobs = []
        for g in GENERALDYG_GRAPHS:
            for r in RATES:
                for seed in range(5):
                    job = {"method": "generaldyg", "dataset": f"snap_{g}_inj{r}", "label": "track",
                           "params": {"SEED": seed, "SELECT": select},
                           "gpu": True, "exclusive": True, "build": build}
                    built = builds.get(f"{job['dataset']}/{seed}")
                    if built is not None:
                        if not 0 < built["build_s"] < BUDGET_S:
                            raise ValueError(f"{job['dataset']} seed {seed}: build time {built['build_s']} s")
                        job["timeout_s"] = round(BUDGET_S - built["build_s"])
                    jobs.append(job)
        return jobs
    def gady(select, build):
        return [{"method": "gady", "dataset": f"snap_{g}_inj{r}", "label": "track",
                 "params": {"SEED": seed, "SELECT": select}, "gpu": True, "exclusive": True, "build": build}
                for g in GADY_GRAPHS for r in RATES for seed in range(5)]
    if stage == "a":
        jobs = generaldyg("test_labels", True) + gady("test_labels", True)
    elif stage == "b":
        jobs = generaldyg("last_epoch", False) + gady("last_epoch", False)
        for job in jobs:
            job["params"]["TIME_BUDGET_S"] = BUDGET_S - MARGIN_S
    else:
        raise ValueError(f"stage {stage!r}: a or b")
    assert {j["dataset"] for j in jobs} <= set(TEST_EDGES)
    return jobs


def smoke3_jobs():
    """The DyGLib and NetWalk gates on snap_uci_inj10, then their timings on each regime's largest graph."""
    budget = {"TIME_BUDGET_S": BUDGET_S - MARGIN_S}
    def dyglib(method, dataset, **params):
        return {"method": method, "dataset": dataset, "label": "track-smoke",
                "params": {"SEED": 0, **params, **budget}, "gpu": True, "exclusive": True, "build": True}
    def netwalk(dataset):
        return {"method": "netwalk", "dataset": dataset, "label": "track-smoke", "params": {"SEED": 0},
                "gpu": False, "exclusive": True, "build": True}
    gates = [dyglib(m, "snap_uci_inj10") for m in DYGLIB] + [netwalk("snap_uci_inj10")]
    timings = ([dyglib(m, d, NUM_EPOCHS=2) for d in ("snap_reddit", "snap_digg_inj10") for m in DYGLIB]
               + [netwalk("snap_digg_inj10")])
    jobs = gates + timings
    assert {j["dataset"] for j in jobs} <= set(TEST_EDGES) | set(ORGANIC_TEST)
    return jobs


# Slowest first by smoke-3's seconds per epoch on snap_reddit (on snap_digg_inj10 only TGN and
# GraphMixer swap).
DYGLIB_SLOWEST_FIRST = ("dyglib_cawn", "dyglib_tgat", "dyglib_dygformer", "dyglib_tcl",
                        "dyglib_graphmixer", "dyglib_tgn", "dyglib_dyrep", "dyglib_jodie")
ORGANIC_LARGEST_FIRST = ("snap_reddit", "snap_mooc", "snap_wikipedia")


def campaign3_jobs():
    """The eight DyGLib models on every track dataset and NetWalk on the injected ones, seeds 0 to 4."""
    assert sorted(DYGLIB_SLOWEST_FIRST) == sorted(DYGLIB)
    assert set(ORGANIC_LARGEST_FIRST) == set(ORGANIC_TEST)
    budget = {"TIME_BUDGET_S": BUDGET_S - MARGIN_S}
    injected = [f"snap_{g}_inj{r}" for g in GRAPHS for r in RATES]
    jobs = [{"method": m, "dataset": d, "label": "track", "params": {"SEED": seed, **budget},
             "gpu": True, "exclusive": True, "build": False}
            for d in ORGANIC_LARGEST_FIRST + tuple(injected) for m in DYGLIB_SLOWEST_FIRST
            for seed in range(5)]
    jobs += [{"method": "netwalk", "dataset": d, "label": "track", "params": {"SEED": seed},
              "gpu": False, "exclusive": True, "build": False}
             for d in injected for seed in range(5)]
    assert {j["dataset"] for j in jobs} == set(TEST_EDGES) | set(ORGANIC_TEST)
    return jobs


def write(name, jobs):
    out = Path(__file__).with_name(name)
    out.write_text(json.dumps(jobs, indent=1) + "\n")
    print(f"[OK] {len(jobs)} runs -> {out}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] in ("campaign-2a", "campaign-2b"):
        write(f"{sys.argv[1]}.json", campaign2_jobs(sys.argv[1][-1], json.loads(Path(sys.argv[2]).read_text())))
    elif sys.argv[1:] == ["smoke-3"]:
        write("smoke-3.json", smoke3_jobs())
    elif sys.argv[1:] == ["campaign-3"]:
        write("campaign-3.json", campaign3_jobs())
    elif len(sys.argv) == 1:
        write("smoke.json", smoke_jobs())
        write("campaign-1.json", campaign_jobs(CAMPAIGN_1))
    else:
        raise SystemExit(__doc__.split("\n\n")[1])
