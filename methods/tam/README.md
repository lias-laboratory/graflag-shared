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

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
