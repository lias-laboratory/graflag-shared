# F-FADE

Frequency Factorization for Anomaly Detection in Edge Streams (WSDM 2021).

Upstream: https://github.com/snap-stanford/F-FADE

## What runs

Upstream's `main.py`, unmodified, at the commit `SOURCE_REF` pins. There is no
patch: `main.py` already writes its score vector to `score.txt` before
computing its own AUC, so the scores GraFlag publishes are the ones the method
measured itself on.

The method is **unsupervised**. It models the time-evolving distribution of
interaction frequencies between node pairs and scores each edge by the
likelihood of its observed frequency; no label is read during training.

## The dataset is rendered, not redirected

F-FADE's `Dataset` parses whitespace-separated `timestamp source destination
label` from a single file. GraFlag stores `source,destination,timestamp` in
`Data.csv` with labels alongside in `Label.csv` — same information, different
column order and a different split across files.

`render_dataset()` writes the four columns in F-FADE's order. Reordering
columns in this script is a smaller and more honest change than patching the
authors' loader to read ours. It streams line by line rather than loading:
`anograph_darpa` is 4.5M records and three parallel arrays of it is memory the
container has no reason to spend.

It checks that the number of records written equals both input line counts.
`zip()` stops at the shorter file, so a `Data.csv` and `Label.csv` that
disagree would otherwise silently truncate the stream and publish scores for a
prefix while calling it the whole.

## The published scores cover a suffix of the stream

This is the thing to know before comparing F-FADE's number with anything else.

Nothing before `--t_setup` edges is scored at all — that prefix is used to set
the model up. Upstream aligns with `dataset.label[-len(F_FADE):]`, and this
integration publishes the matching suffix of the labels rather than the full
column. Pairing the whole label column with a shorter score vector would
misalign every score with a different edge's label and still produce a
plausible AUC.

`metadata.summary.dataset_info` records `scored_split: "stream_suffix"` with
`scored_samples`, `skipped_setup_edges` and `total_edges`, so the property
travels with the result.

## NaN scores are published as computed

`main.py` writes `score.txt` first and *then* replaces NaN with 0 for its own
AUC. This integration publishes the file as written, because zero-filling here
would publish a vector the method did not produce. The evaluator excludes
non-finite scores and reports the count under `filtering`, and
`training_info.nan_scores` records how many there were.

The consequence is worth stating: where NaNs occur, upstream's reported AUC and
GraFlag's differ, because upstream scores those edges 0 and GraFlag excludes
them. Neither is wrong; they are different questions.

## Dependency substitution

Upstream pins `torch==1.4.0`, `numpy==1.19.1`, `scipy==1.1.0` and
`scikit_learn==0.22.2`.

**numpy is pinned below 1.24**, not left current: `model.py:246` calls
`np.int`, which numpy 1.24 removed after deprecating it in 1.20. The first run
of this integration died there with `module 'numpy' has no attribute 'int'`
after building and rendering the whole 1.1M-edge stream. Pinning restores the
era the code was written against, which is a smaller change than rewriting the
authors' array construction.

**torch is not pinned**: 1.4.0 has no wheel for a current Python, so the image
installs a current CPU build. The operations F-FADE uses are stable across that
gap, but this is a substitution rather than the authors' declared environment,
and a number from it should be read with that in mind.

## The seed reaches main.py

Upstream's `main.py` is a separate interpreter, and it draws from Python's
`random` (`random.shuffle` and `random.choice` in `model.py`) and from torch's
weight initialisation. The `seed_all()` in `train_graflag.py` seeded only its
own process, so until 2026-12-03 no two runs agreed, even at the same seed: on
ISCX at seed 0, Phase A gave AUC 0.5753 and Phase A-2 0.5192. The subprocess
now seeds itself (`random`, NumPy, torch, and `PYTHONHASHSEED` through the
environment) and then runs `main.py` unchanged as `__main__`; upstream's code
is not patched.

The seed alone was not enough. Two runs at seed 0 on ISCX published the same
first 23,547 of 1,065,539 scores; then one score differed in the eighth
significant digit (0.82122697 against 0.82122700), and F-FADE's frequency
thresholds carried the difference on (AUC 0.5423 against 0.5284). Run in its
own image on one node, three times at seed 0 with torch's default 20 threads,
F-FADE gave three different runs (AUC 0.548, 0.527 and 0.540); with one
thread, three byte-identical ones (0.5461), in 150 s instead of 57 s. torch's
multithreaded CPU kernels do not add in a fixed order (the image runs torch
2.14.1; on a laptop with torch 2.6 the same code was reproducible threaded),
and at one seed that noise was larger than the spread across seeds.

So `_THREADS=1` is the default: `train_graflag.py` sets `OMP_NUM_THREADS` and
`MKL_NUM_THREADS` for upstream's process, and a seed then reproduces a run:
three `graflag run`s at seed 0 on ISCX, at the same time on the cluster's
three nodes, published byte-identical scores (AUC 0.5461406549877852, the
value of the three single-threaded runs on one node).

**F-FADE's run times are single-threaded.** Median over the seeded runs, one
thread against torch's default: 146 s against 62 s on ISCX, 395 s against
303 s on DARPA. `_THREADS=0` leaves torch its default, faster and not
reproducible.

Single-threaded, over seeds 0-4 (`benchmark/seeds/jobs-threads.json`, all
verified): DARPA 0.9164 +- 0.0077 (0.9036 to 0.9227), ISCX 0.5388 +- 0.0114
(0.5253 to 0.5537). Each seed published its own score vector, and the three
repeats of seed 0 on ISCX one vector. These spreads are the seed's alone; the
spreads measured before, unseeded or threaded, also held the threads' noise.

## CPU only

`_GPU=-1`. F-FADE trains a small embedding online rather than a GPU model and
its own `run.sh` sizes the work for a CPU, so the image carries the CPU torch
wheel and declares no device.

## Verification

| Dataset | Params | Gate 2 | Gate 3 (`auc_roc`) | Gate 4 |
|---|---|---|---|---|
| `anograph_darpa` | upstream defaults | completed, 173 s, 2,389 MB | **0.9186** | 0 failed, 1 warned, 3 passed |
| `anograph_iscx` | `EPOCHS=1 ONLINE_TRAIN_STEPS=2` | completed, 25 s, 1,146 MB | 0.5023 | 0 failed, 2 warned, 2 passed |

On DARPA — F-FADE's own paper dataset — `main.py` prints `AUC:
0.9186416535125347` and the evaluator computes **0.9186** independently from
the published vector. That agreement is the check that matters: the scores in
`results.json` are the ones the method measured itself on.

4,214,099 edges scored of 4,554,344; the first **340,245** went to `--t_setup`
and carry no score, and the published ground truth is the matching suffix.

The ISCX row is a deliberately reduced smoke run — one epoch against the
default five, on a dataset F-FADE does not publish on. It is recorded to show
the pipeline end to end, not as the method's performance, and 0.5023 should
not be read as one.
