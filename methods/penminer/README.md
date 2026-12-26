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

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
