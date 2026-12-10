# TAM

TAM (Qiao and Pang, NeurIPS 2023) scores a node by its local affinity: the
mean similarity of its embedding to its neighbours'. The premise is one-class
homophily: normal nodes resemble their neighbours more than anomalies do. TAM
learns the embeddings with a two-layer GCN trained to maximise that affinity.
It trains on truncated graphs, from which the edges joining the most
dissimilar nodes are removed, so that anomalies' edges to normal nodes do not
pull them toward their neighbours. It truncates K times in a row and trains T
models after each truncation. A node's score is `1 - min-max(affinity)`,
averaged over every model so far. Nothing uses the labels except the AUC
upstream prints.

## What runs

Upstream's `train.py` at commit `e82ead0`, with three patches, applied in
order.

`patches/visible-gpu.patch`: upstream sets `CUDA_VISIBLE_DEVICES=3`, the
fourth GPU of the authors' machine, at import. A service here sees one GPU,
so torch would see none. TAM then fails rather than falling back to the CPU,
because its model loop appends models only when CUDA is available. The patch
removes that line.

`patches/seed.patch`: upstream writes the six seeding calls (dgl, numpy,
torch, CUDA, `random`) and comments them out, so `--seed` reaches only
`PYTHONHASHSEED`. Two things are random: the weights of the T x K models and
each node's truncation threshold, which `graph_nsgt()` draws with
`np.random.random_sample()`. The patch restores the six lines exactly as
written.

`patches/expose-scores.patch`: after each truncation `train.py` prints the AUC
of the averaged score and keeps nothing. The patch saves the last
truncation's vector and that AUC after the loop.

Upstream reads `./data/<name>.mat` (`Network`, `Attributes`, `Label`).
`train_graflag.py` renders the `bond_*` graph there with
`graflag_runner.write_mat`: the adjacency made symmetric, the features and the
labels as 0/1. Upstream row-normalises the features of four graphs it names
(Amazon and YelpChi, from CARE-GNN); every other graph, Reddit included, is
read as stored, and so is every graph here.

`adj_to_dgl_graph()` builds a DGL graph that nothing uses. It needs networkx's
`from_scipy_sparse_matrix`, removed in networkx 3, so the image pins
`networkx<3`; DGL 2.4 still accepts the old constructor, with a deprecation
warning.

**Which nodes are scored.** All of them. TAM is unsupervised and
transductive: it trains on the whole graph and scores every node
(`scored_split` `all_nodes`), as the other static node methods here do.

**Which result.** The score after the last truncation, the last AUC upstream
prints. No epoch or truncation is chosen; no choice reads a label.

## Parameters

The protocol runs one configuration on every graph. The README's: "T=3 and
K=4 are used for all datasets" (`_N_TREE=3`, `_CUTTING=4`). `train.py`'s own
`--cutting` default is 18; the README's statement is taken, being the one the
authors give for every dataset. The README sets K=7 for three graphs larger
than any here. `lambda`, the weight of a one-class regulariser, is 0:
`train.py`'s default and the paper's value for graphs with real anomalies. The
paper uses 1 for graphs with injected anomalies; choosing it per graph would
need to know how its anomalies arose. `train.py` fixes the learning rate
(1e-5) and the epochs per model (500) after parsing its arguments, so they are
not exposed. Embedding size 128, no weight decay.

## Needs a GPU, and memory quadratic in the nodes

TAM cannot run on the CPU (see the first patch); the script refuses at once
without CUDA. It holds the adjacency as dense N x N matrices, on the host and
on the GPU, several of them at once: about 0.5 GB each for Reddit's 10,984
nodes, and 32 GB each for `bond_inj_flickr`'s 89,250. At least `adj`,
`raw_adj` and the T truncated copies are on the GPU together. When those
alone exceed the GPU's memory, 148 GiB for Flickr, the script raises torch's
`OutOfMemoryError` before `train.py` starts. Left to run, `train.py` would
first build two dense float64 copies of the adjacency in host memory, 64 GB
each for Flickr, which on a host large enough to try ends in the kernel's OOM
killer rather than in an error. The protocol reports the run as out of
memory, not as a score. The bound is 3.4 GiB for `bond_enron`, the largest
graph that fits.

`calc_distance()` prints every node's index as it goes, so the method log has
one line per node.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 come from
the campaign on the cluster, `benchmark/tam/jobs.json` (2026-12-04 and 05):
seeds 0 to 4 on each graph, each run alone on its node, and seed 0 three more
times on `bond_inj_cora`. All 38 runs that started completed and passed gate 4
(0 failed; the one warning on each is `scored_split` `all_nodes`, explained
above). On `bond_inj_flickr` the script raised its `OutOfMemoryError` ("5
dense 89250 x 89250 float32 matrices ... 148.4 GiB, and this GPU has 14.6
GiB") before `train.py` started; the protocol recorded the run as out of GPU
memory and skipped seeds 1 to 4. AUROC and AUPRC are the mean +- sd over seeds
0 to 4, from `graflag evaluate`; the run time is the median and the memory the
maximum, from the runner.

| Dataset | Runs | AUROC | AUPRC | Run time | Peak memory (host / GPU) |
|---|---|---|---|---|---|
| `bond_books` | 5/5 | 0.5200 +- 0.0219 | 0.0208 +- 0.0010 | 61 s | 1,750 / 251 MB |
| `bond_disney` | 5/5 | 0.5020 +- 0.0101 | 0.0878 +- 0.0044 | 42 s | 1,720 / 129 MB |
| `bond_inj_cora` | 5/5 | 0.7473 +- 0.0044 | 0.1566 +- 0.0031 | 161 s | 1,895 / 597 MB |
| `bond_weibo` | 5/5 | 0.8396 +- 0.0040 | 0.2601 +- 0.0016 | 1,386 s | 3,288 / 3,291 MB |
| `bond_reddit` | 5/5 | 0.5741 +- 0.0009 | 0.0432 +- 0.0005 | 2,074 s | 3,657 / 5,383 MB |
| `bond_enron` | 5/5 | 0.2829 +- 0.0032 | 0.0003 +- 0.0000 | 3,174 s | 4,696 / 8,177 MB |
| `bond_inj_amazon` | 5/5 | 0.6942 +- 0.0121 | 0.2749 +- 0.0110 | 3,216 s | 4,240 / 8,447 MB |
| `bond_inj_flickr` | 0/5 | out of GPU memory | | 186 s (wall) | |

**One seed, four runs.** Seed 0 ran four times on `bond_inj_cora`, on all
three nodes: one score vector, byte for byte (AUROC 0.7462, AUPRC 0.1519).
Seed 0 on the cluster also gives the local check's AUROC (below) to four
decimals on six of the seven graphs. The seventh is `bond_books`, 0.5558 here
against 0.4692, for the reason explained below.

A local check (2026-12-04, one 12 GB GPU) built the image from this directory
and ran it under `graflag_runner` exactly as a service would, with no network
and the dataset mounted read-only, on every graph but `bond_inj_flickr`.
AUROC and AUPRC were computed with scikit-learn from `results.json`. In every
run they equal the AUC upstream printed after its last truncation, to the last
digit, so the published vector is the one upstream scored. The run time and
peak memory are the runner's.

| Dataset | Seed | Run time | Peak memory (host / GPU) | AUROC | AUPRC |
|---|---|---|---|---|---|
| `bond_books` | 0 | 34 s | 1,718 / 301 MB | 0.4692 | 0.0188 |
| `bond_disney` | 0 | 13 s | 1,690 / 179 MB | 0.5014 | 0.0853 |
| `bond_inj_cora` | 0 | 100 s | 1,847 / 647 MB | 0.7462 | 0.1519 |
| `bond_weibo` | 0 | 780 s | 2,767 / 3,341 MB | 0.8339 | 0.2579 |
| `bond_reddit` | 0 | 1,194 s | 2,741 / 5,433 MB | 0.5737 | 0.0427 |
| `bond_enron` | 0 | 1,852 s | 4,006 / 10,924 MB | 0.2843 | 0.0003 |
| `bond_inj_amazon` | 0 | 1,911 s | 4,919 / 8,497 MB | 0.7029 | 0.2748 |

The GPU peaks are well above the script's bound (3.4 GiB for `bond_enron`):
the bound counts only the matrices that are certainly resident at once, so it
refuses only a graph that cannot fit at all. A graph between the bound and the
GPU's memory may still run out of memory in `train.py`, which the protocol
records the same way.

The seed: on `bond_books`, seed 0 run twice gave byte-identical score vectors
on the GPU, and seed 1 gave a different one (AUROC 0.5128). The four runs on
`bond_inj_cora` above show the same on the cluster.

### On `bond_books` the score is rounding

One of `bond_books`' 21 features is 193,978 for every node; the other twenty
average below 1. That feature fixes the direction of every node's feature
vector: the cosine between two nodes' features exceeds 0.9999999999 for 95% of
2,000 random pairs. TAM reads the features as stored, as upstream does for
every graph but the four it names, and its embeddings inherit that direction.
Its loss, minus the sum of the nodes' affinities, stays within 0.0005 of
-1,418 in every one of the 120 values it prints, from the first epoch on:
every node's affinity is 1 to float32 precision. The min-max normalisation of
the score then spreads rounding differences over [0, 1]. The published vector
takes 4 distinct values over the 1,418 nodes in the local check and 5 on the
cluster, and the two rank the nodes unrelatedly (Spearman -0.02). On the other
graphs, in the local check, it takes as many distinct values as there are nodes
on `bond_disney` and 57% as many on `bond_reddit`, the fewest.

So the `bond_books` AUROC, 0.5200 +- 0.0219, measures rounding on a given GPU,
not TAM. Row normalisation, which upstream applies to four graphs, scales each
node's vector without changing its direction, so it would not change this. The
protocol keeps upstream's input and reports the number as measured, with this
note.

Upstream's README reports AUROC 0.6023 on Reddit. Its `data/Reddit.mat` is
GraFlag's `bond_reddit`: the same 168,016 adjacency entries, features and 366
anomalies (checked 2026-12-04). At K=4 and T=3, seed 0 gives 0.5737 here and
the five seeds on the cluster 0.5741 +- 0.0009.
