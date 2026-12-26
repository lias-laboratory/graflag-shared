# SedanSpot

SedanSpot (Eswaran and Faloutsos, ICDM 2018) detects anomalous edges in a
stream. It keeps a bounded reservoir sample of the edges seen so far, weighted
so that bursts are down-sampled. It scores each new edge by how much adding it
raises the fraction of random walks from its source that visit its
destination. An edge that joins sparsely connected parts of the sample scores
high. Nothing is trained and nothing uses the labels.

## What runs

Upstream's program, unmodified, at commit `b8648ff`: the image clones it and
builds it with upstream's own Makefile. On Linux that Makefile compiles with
`g++ -O3` and links `boost_program_options`, upstream's one dependency. Its
macOS Boost path only adds an `-I` and an `-L` that do not exist. There is no
patch.

`train_graflag.py` does three things: it rewrites the dataset into the columns
upstream reads, runs the binary, and publishes the score the binary prints for
each edge, in stream order.

## The data, rewritten

Upstream reads `time,source,destination,weight,label`. GraFlag stores
`source,destination,timestamp` in `Data.csv`. The script writes each edge
with weight 1 and label `-`, upstream's "no label". The program would not read
a label anyway, since `Edge::label` is parsed and never used. So the labels
never reach it.

Upstream groups edges by timestamp and weights its reservoir by the time since
the previous group. It does not check the order. An edge earlier than the one
before it would give a negative gap, and that would silently invert the
sampling priorities of its group. The script therefore refuses an unsorted
stream, and a timestamp that does not fit the `int` that upstream parses with
`stoi`. DARPA and ISCX are both sorted, with integer times from 1 (46,572
distinct on DARPA, 165,043 on ISCX).

## Parameters: the paper's, not the command line's

| Source | Walks `N` | Restart `alpha` | Sample `S` |
|---|---|---|---|
| The paper (Sec. VI, Q1, its accuracy experiments) | 100 | 0.15 | 10K |
| Upstream's command-line defaults | 50 | 0.15 | 10,000 |
| Upstream's `make test` example | 50 | 0.15 | 500 |
| The MIDAS paper's runs of SedanSpot | -- | -- | 500 |

The benchmark runs every method at its authors' published defaults, so this integration uses the paper's setting:
`_NUM_WALKS=100`, `_RESTART_PROB=0.15`, `_SAMPLE_SIZE=10000`, directed. The
MIDAS paper says it followed "the original paper (sample size 500)". The
paper's text gives 10K, and 500 is only the size in upstream's example.

The first `_SAMPLE_SIZE` edges of a stream score exactly 0, because upstream
scores nothing until its reservoir is full. They are published as the program
scored them, and their anomalies count against it. The summary records how
many edges and anomalies that is (`warmup_edges`, `warmup_anomalies`): 2
anomalies on DARPA and 4 on ISCX.

Upstream prints each score with `cout`'s default six significant digits. That
text is the published vector, so scores that differ beyond six digits tie.

## What the seed changes

Upstream's `--seed` calls `srand()`. The script passes `_SEED + 1`, because
glibc reads `srand(0)` as `srand(1)`, which would make seeds 0 and 1 the same
run (the same fix as MIDAS's). `rand()` drives the reservoir's priorities and
the neighbour each walk step picks.

The seed does not reach the walk lengths. They come from a
`std::default_random_engine` member of `Scorer` that is never seeded, so every
run draws the same sequence of lengths. The seed still changes the scores, and
a run at a given seed is deterministic.

## No GPU

SedanSpot is CPU-only C++. The method declares no `_GPU`, and it should run
with `--no-gpu`.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
