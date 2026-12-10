# PENminer

PENminer (Belth, Zheng and Koutra, KDD 2020) mines *activity snippets*:
small groups of edge updates that recur in a stream. It scores how
*persistent* each snippet is, that is, how long and how regularly it has
recurred, which is not the same as how often. Its streaming anomaly variant
(the paper's Sec. 5.3) places each new snippet occurrence in a random cut
forest as the point (persistence, log10 of frequency + 1). The occurrence's
anomaly score is its collusive displacement in that forest. Nothing is trained
and nothing uses the labels.

## What runs

Upstream's code at commit `56f16b3`, unmodified, as `main.py -a True` with
`rrcf` 0.4.4 (upstream names no version). `train_graflag.py` rewrites the
dataset into upstream's update format and runs it. It then publishes the
scores upstream saves with `np.save`, after two checks against the input.

**One score per edge, checked.** At `k_max = 1` an update has exactly one
snippet: the edge itself under the ID view. Upstream then saves one score per
update, in stream order, and saves each score's update time beside it. The
script refuses the scores unless there is exactly one per edge, *and* the
saved times equal the stream's timestamps, edge by edge. `k_max` is therefore
fixed at 1 here. A larger snippet size gives several scores per update, which
do not align with edges.

**The labels stay out of the snippets.** Upstream's update rows are
`op,u,v,w,u_label,v_label,edge_label,...,timestamp`. The edge label is part
of a snippet's identity, so writing the dataset's label there would let the
labels choose the snippets. Upstream ships `darpa_ip_without_labels` for the
same reason. Every edge is written as an insertion (`1`) of weight 1, with node
labels 0 (ignored under the ID view) and the one edge label 0.

Upstream reads its input relative to its own source file and writes its
output relative to the working directory. The rewritten stream and the `.npy`
files therefore live in the container's copy of the clone, and neither reaches
the share. The script also refuses an unsorted stream, since upstream assumes
time order.

## Parameters: the paper's anomaly experiment

Sec. 5.3.3 uses "the same alpha, beta and gamma as Sec. 5.3.2", which Table 5
gives as Fig. 7's: sPENminer, `k_max` 1, the ID view, alpha 1, beta 0.2,
gamma 10. Appendix A.5 gives 10 trees of at most 256 leaves. Those are the
`.env` defaults. Upstream's command line defaults to exponents of 1. At
`k_max = 1` a snippet lasts 0 seconds, so the window size does not matter
(Table 5's note).

## What the seed changes

Upstream calls `np.random.seed(seed)` and draws every random choice from
numpy: the forest's cuts, and which leaf a full tree forgets. `_SEED` is
passed through unchanged, because numpy treats seed 0 as a seed of its own.
On a 20,000-edge slice of ISCX, seed 0 run twice gave identical vectors, and
seeds 0 and 1 differed.

## A swallowed error, counted

Upstream catches a `RecursionError` from the forest, prints only whether the
point is a leaf, and carries on with that tree possibly half-updated. The
script counts those lines. With `--verbose False` upstream prints no other
bare `True` or `False`. It records the count as
`recursion_errors_caught_by_upstream` in the summary and logs a warning when
the count is not zero.

## No GPU

Pure Python on the CPU, about 700 edges per second on a workstation: 25
minutes for ISCX, 1.8 hours for DARPA. Run it with `--no-gpu`.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). The image built on the
cluster's manager and was pushed to its registry. Gates 2 to 4 come from the
campaign, `benchmark/penminer/jobs.json` (below the local check).

A local check built the image from this directory and ran it under
`graflag_runner` exactly as a service would, with no network and the dataset
mounted read-only. On a 20,000-edge slice of ISCX it published 20,000 scores
whose times matched the stream's, and upstream caught no recursion errors.
Full local runs are in the table below.

| Dataset | Seed | Run time | Peak memory | AUROC | AUPRC | Recursion errors |
|---|---|---|---|---|---|---|
| `anograph_iscx` | 0 | 1,503 s | 405 MB | 0.6811 | 0.0638 | 0 |
| `anograph_darpa` | 0 | 6,510 s | 1,063 MB | 0.8799 | 0.9205 | 0 |
| upstream's DARPA copy | 0 | 6,181 s | 1,763 MB | 0.8295 | 0.8917 | 0 |

AUROC and AUPRC were computed with scikit-learn from `results.json`; the run
time and peak memory are the runner's.

For DARPA the paper reports sPENminer at AUROC 0.8359 +- 0.01 (Table 3), on
upstream's own DARPA copy. That copy has the same 4,554,344 edges and the
same 2,737,209 anomalies as GraFlag's (AnoGraph's preprocessed copy), but its
times are minutes from 0 to 87,725, where GraFlag's are 46,572 consecutive
steps, and it orders edges within a time differently. Persistence is measured
over time gaps, so the copy can move the score. The last row is the same image
run on upstream's copy, rewritten into `Data.csv` / `Label.csv` (a label is 1
where upstream's edge label is not `-`).

On upstream's copy the image gives 0.8295, inside the paper's 0.8359 +- 0.01,
so the integration reproduces the paper. On GraFlag's copy the same image, at
the same seed and parameters, gives 0.8799. The 0.05 between them comes from
the copy, its times and its order within a time, not from the integration.
The benchmark keeps GraFlag's copy, the one every other edge-stream method
here reads.

### On a three-node GPU cluster

The campaign, `benchmark/penminer/jobs.json` (2026-12-05), ran seeds 0 to 4 on
both streams at the paper's setting, on the CPU (`--no-gpu`), each run alone
on its node (`--exclusive`), with a budget of 4 hours of running time per run.
Nine runs completed and passed gate 4 with 0 failed; the tenth, DARPA at seed
3, was stopped by the budget after 4.02 hours and published nothing. It is
reported as a timeout and was not rerun (`benchmark/PROTOCOL.md`). AUROC and
AUPRC are the mean +- sd over the completed seeds, from `graflag evaluate`;
the run time is the median and the memory the maximum, from the runner.

| Dataset | Runs | AUROC | AUPRC | Run time | Peak memory |
|---|---|---|---|---|---|
| `anograph_darpa` | 4/5 (seed 3 timed out) | 0.8799 +- 0.0045 | 0.9183 +- 0.0038 | 13,939 s | 1,259 MB |
| `anograph_iscx` | 5/5 | 0.6036 +- 0.0863 | 0.0527 +- 0.0111 | 3,174 s | 469 MB |

Gate 4 gave two warnings on every run, both expected for an online detector:
the whole stream is scored (`scored_split` is `all_edges`; PENminer scores each
edge as it arrives and fits nothing beforehand), and upstream computes no AUC
of its own, so there is nothing to cross-check. No run recorded a recursion
error caught by upstream. Each seed gives a different score vector
(`validation/seed_check.py`), and seed 0 gives exactly the local check's AUROC
and AUPRC on both streams.

The seed matters far more on ISCX (AUROC 0.4842 to 0.6811 over the five
seeds) than on DARPA (0.8737 to 0.8845). The cluster's cores ran it about
twice as slowly as the workstation above (DARPA's completed runs took 3.8 to
4.0 hours, against 1.8 locally), which is what put a DARPA run over the budget.
