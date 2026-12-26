# anograph

AnoGraph: Sketch-Based Anomaly Detection in Streaming Graphs (KDD 2023).
Depending on `_ALGORITHM`, scores either **time windows** or **edges** — see
"One method, two granularities" below.

## The published scores are upstream's own

The Dockerfile clones https://github.com/Stream-AD/AnoGraph at the commit
`SOURCE_REF` pins and builds its C++; `train_graflag.py` runs the resulting
binary and publishes the scores **the binary wrote**. Upstream emits them to
`../results/<algorithm>_<dataset>[_<tw>_<et>]_score.csv` as one `score label`
pair per line (`utils.cpp:8-15`), and that is the same file upstream's own
`metrics.py` reads to produce the AUCs in the paper.

This was not always true, and the reason it was not is worth keeping:

- `setup_anograph_data` used to write `../data/<name>.csv` and
  `<name>_label.csv`. Upstream's `ReadUtils` opens `../data/<name>/Data.csv`
  and `../data/<name>/Label.csv` (`utils.cpp:26,43,57`) — different paths, so
  the binary never saw an input.
- It did not say so. Every reader answers a NULL from `fopen` with `exit(0)`,
  so a run that read nothing at all exited **successfully** with an empty
  results directory.
- The integration filled the gap with a local density heuristic and published
  that. The premise written down at the time — "the binary reports a single
  AUC and no per-edge score" — was simply wrong; it writes a full score file.

So the fix was to hand upstream its input where it looks for it, and three
checks now stand between a silent failure and a published number:
`run_anograph` deletes the score file before the run so a stale one cannot be
read back as this run's result, treats a nonzero exit as fatal, and treats *no
score file after a zero exit* as fatal too — that last one being exactly what
`exit(0)` looks like from the outside.

## Verified against upstream, score for score

`anograph_iscx` is byte-identical to the ISCX that ships in upstream's `data/`
(`cmp` reports no difference; 1,097,070 edges, 46,456 anomalous either side).
That makes a direct reproduction possible, and it was run: upstream's own
`demo.sh` path — `process_data.py ISCX 60 100`, `./main anograph ISCX 60 100 2
32`, `metrics.py` — against this method's `results.json` from
`graflag run -m anograph -d anograph_iscx`.

| | upstream | GraFlag |
|---|---|---|
| windows scored | 2751 | 2751 |
| AUC | 0.9480 | 0.9480 |
| labels | — | identical |
| scores | — | identical, `max |difference| = 0` |

Not "close": the same 2751 floats in the same order. `graflag evaluate` then
reports `auc_roc` 0.948, the same number the binary computes for itself, which
is the cross-check that the scores reaching `evaluation.json` are still the
ones the method produced.

Worth noting for anyone reproducing it by hand: upstream's `main` writes into
`../results/`, a directory its repository does not contain, and `fopen` failing
there is as quiet as everywhere else in this codebase — the binary runs, prints
its timings, and leaves nothing behind. `mkdir -p ../results` first. The
container has always created it; only a manual run is exposed.

## The seed reaches the hash functions

Upstream draws its count-min hash functions with `rand()` (`hcms.cpp:19-20,
33-34`) and never calls `srand`, so before 2026-12-03 every run drew the same
ones whatever `_SEED` said.
`patches/0002-seed-hash-functions.patch` seeds `rand()` from
`ANOGRAPH_SEED`, which `train_graflag.py` sets to `_SEED + 1`. Besides the
missing includes, it is the only change to upstream's code that a default run
executes; `patches/0003` (below) is inert unless `_HASH_FAMILY=universal`.

The offset is there because glibc reads `srand(0)` as `srand(1)`: handing the
binary the seed itself would make seeds 0 and 1 the same run. And a `rand()`
never seeded gives the sequence `srand(1)` gives (C standard, 7.22.2.2), so
seed 0, now the default instead of 42, draws exactly the hash functions
upstream's own run draws, and the comparison above still holds score for
score.

### What the seed changes: less than a random sketch

The hash family is `hash(x) = (a*x + b) mod buckets` (`hcms.cpp:19-20,41-44`),
with `a` drawn from 1 to 31 and `b` from 0 to 31, and `buckets` is 32, a power
of two. When `a` is odd it is invertible mod 32, so the row puts node `x` in
the bucket of `x mod 32`: every odd `a` gives the same partition of the nodes,
and `a` and `b` only relabel its buckets. An even `a = 2^k * m` partitions by
`x mod 2^(5-k)`, a coarser one. So the seed does not draw a random partition
of the nodes; per row it draws how many trailing zero bits `a` has, and a row
with an odd `a` buckets by node id whatever the seed.

A prime number of buckets does not change this: with 31 buckets every `a` is
invertible mod 31, so every row of every seed puts node `x` in the bucket of
`x mod 31`, relabelled.

### A hash family that draws a split per seed (not upstream's)

`patches/0003-universal-hash-family.patch` adds `_HASH_FAMILY=universal`:
the bucket becomes `((a*x + b) mod P) mod 32` with `P = 2^31 - 1`, `a` drawn
from 1 to `P - 1` and `b` from 0 to `P - 1`, in 64-bit arithmetic. That is the
Carter-Wegman family, under which each seed draws its own split of the node
ids and every bucket is used. It is GraFlag's change to the method, for
sensitivity runs only: the default, `_HASH_FAMILY=upstream`, leaves the
authors' hash and draws untouched, and any other value stops the binary
(exit 2) rather than falling back to either family.

Checked before any cluster run, on builds with and without the patch:

- At the default, all four algorithms at two seeds wrote score files
  byte-identical to the unpatched binary, on a uniform and on a heavy-tailed
  synthetic stream, and the hash put ids 0 to 29,999 in the same buckets at
  seven seeds.
- Under `universal`, 10 sketch rows (five seeds, two rows) gave 10 different
  splits, none of them `x mod 32`, the fullest bucket within 1.4% of an even
  share. Upstream's draws at the same seeds gave 3 splits, half of them
  `x mod 32`, and a fullest bucket of up to four times its share.

That second line is more than a lost bucket. The two `anograph*` algorithms
draw a new sketch for every time window and score the window by the density
of the sketch's densest block. When both rows of a window's sketch draw an
even `a`, the same edges are squeezed into a quarter, an eighth or fewer of
the cells, and the block is denser for a reason that has nothing to do with
the graph. On a synthetic stream of uniform edges with two anomalous windows,
upstream's hash scored the normal windows 75, 150 or 300 by that draw alone,
so several outranked the anomalous windows' 103; under the universal family
every normal window scored 75 and both anomalous ones 103.

## The sketch is 32 buckets, not 1024

`_NUM_BUCKETS` was `1024` in this `.env`, a number with no upstream provenance:
`demo.sh` passes `2 32` on all four of its datasets, and those are the settings
its published results are measured at.

It is not an off-spec parameter, it is an unrunnable one. `anograph` and
`anograph_k` score a window by greedily peeling the sketch matrix —
`getAnographDensity` (`anograph.cpp:118-150`) runs `2 * buckets` rounds, each
calling `pickMinRow`, `pickMinCol` and `getMatrixDensity` at O(buckets^2), once
per sketch row per graph. The cost is cubic in the bucket count: about 10^9
operations for ISCX at 32, roughly 3.5 * 10^13 at 1024. A run at 1024 was left
going for thirteen minutes on a worker, at a flat 268 MB, without scoring a
single one of its 2751 windows. At 32 the whole method finishes in 4.2 s.

This is the second defect the first one was hiding. While the binary was being
handed its input at a path it does not read, it returned instantly and
successfully every time, so nothing ever executed the scoring path and nobody
could discover that the declared parameters would not finish. Restoring the
input is what exposed the parameter.

## One method, two granularities

`_ALGORITHM` selects one of upstream's four, and they do not all score the same
thing. This decides the `result_type`, so it changes what `graflag evaluate`
computes over:

| `_ALGORITHM` | Subcommand | Scores | `result_type` |
|---|---|---|---|
| `anograph` | `anograph` | time windows | `GRAPH_ANOMALY_SCORES` |
| `anographk` | `anograph_k` | time windows | `GRAPH_ANOMALY_SCORES` |
| `anoedgeg` | `anoedge_g` | edges | `EDGE_STREAM_ANOMALY_SCORES` |
| `anoedgel` | `anoedge_l` | edges | `EDGE_STREAM_ANOMALY_SCORES` |

The `ALGORITHMS` table in `train_graflag.py` holds the subcommand, the
granularity and the positional argument order as upstream's `demo.sh` spells
them, so adding an algorithm is a row rather than a branch.

Every parameter now reaches the published scores, because the binary is the
only thing producing them. (Under the heuristic, `_NUM_ROWS`, `_NUM_BUCKETS`,
`_K` and `_THRESHOLD` reached the binary alone and changed nothing that was
published.)

## The graph algorithms need labels generated per run

`Label_<tw>_<et>.csv` ships with no dataset: `demo.sh` regenerates it before
every run, because a window counts as anomalous only once it holds
`_EDGE_THRESHOLD` anomalous edges — so the same stream has different ground
truth at different settings. `prepare_graph_labels` runs upstream's
`process_data.py` to produce it.

Two things are checked before the binary is allowed to run, both of which
otherwise surface as SIGABRT with no message (upstream's `assert(graphs.size()
== labels.size())` at the end of `loadGraphData`):

- **The stream must be sorted by timestamp and start in time bin 0.**
  `loadGraphData` closes the current graph whenever `t/time_window` changes,
  counting from `cur_time = 0`, while `process_data.py` groups by the distinct
  values of the same quotient. They agree on the window count only under those
  two conditions.
- **The window labels must have both classes.** A stream that is short, finely
  windowed, or cleaner than the paper's yields a single class, and every metric
  in `RESULTS_STANDARD.md` is undefined over it. Failing here beats publishing
  a result nothing can be computed from.

The edge algorithms skip both: they score every edge and never window.

## Parameters

Declared as a `Config` dataclass; the `.env` supplies the defaults and
`--params NAME=value` overrides one. `_ALGORITHM` is validated in
`__post_init__` — without the check a typo reaches the binary and returns as an
unexplained non-zero exit. There is no `_GPU`: the binary is CPU-only.

**`_TIME_WINDOW=60` and `_EDGE_THRESHOLD=100` are ISCX's settings.** Upstream's
`demo.sh` uses `30` and `50` for DARPA, so:

```bash
graflag run -m anograph -d anograph_darpa --params TIME_WINDOW=30 EDGE_THRESHOLD=50
```

At the ISCX defaults DARPA still produces both classes (777 windows, 232
anomalous, against 1,553 and 412 at the paper's settings), so nothing fails —
the numbers are just not the ones the paper reports.

## Datasets

`SUPPORTED_DATASETS=anograph_*`. Two input shapes are accepted:

- **Native AnoGraph format** — `Data.csv` (`src,dst,timestamp`) plus
  `Label.csv`, one label per row. `anograph_darpa` and `anograph_iscx` ship
  this and are already sorted and bin-0 aligned.
- **GraFlag snapshot format** — `acc_*.npy` plus `split.npz`, converted on the
  fly. Edges are read out of the accumulated adjacency snapshots, the split's
  `test_neg` (the injected anomalies — see `split_test_edges`) are labelled 1,
  and any anomaly not already present as an edge is appended.

Either way the input is written to `/app/src/data/graflag_data/`, because the
binary addresses datasets by name relative to its own code directory.

**On snapshot datasets the published stream is the whole graph, not a test
split.** Converting `uci_snapshot` yields 115,078 edges of which 37 are
anomalies; the other 115,041 include every training edge. Read the resulting
AUC accordingly.

## Scores

Higher means more anomalous, the direction `graflag_evaluator` assumes, and
ground truth is 1 for an anomaly — both as upstream writes them. The scores are
**not** normalised here; they are the binary's raw output, so they compare
directly against the paper.

For an edge algorithm, `edges` and `timestamps` accompany the scores in stream
order. For a graph algorithm, `graph_ids` is the window index — there is no
edge to attach a window score to. `metadata.summary.results.auc_published_scores`
is the AUC of exactly what was published, and
`metadata.summary.scores_are` names the file it was read from.

## Scored split

The whole stream: `scored_split` is `all_windows` for the graph algorithms and
`all_edges` for the edge algorithms, and `scored_samples` counts them. That is
the method, not a shortcut. AnoGraph is an online sketch method: it fits
nothing, and each window is scored from the sketches of the stream up to it,
so there is no training split to hold out. `graflag verify` warns that the
split is not `test`; for AnoGraph that warning is expected.
