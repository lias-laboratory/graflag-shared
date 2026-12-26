# PREM

PREM (Pan, Liu, Zheng and Pan, ICDM 2023) detects anomalous nodes without
message passing during training. It computes, once, each node's k-hop
neighbourhood aggregate minus the node's own weighted features. It then trains
a linear discriminator to tell a node's features from its own aggregate
(label 0) and from the aggregate of a randomly shuffled node, or the
shuffled node's features (label 1). A node's anomaly score is the negative
cosine similarity between its features and its aggregate after the two
projections. Nothing uses the labels except the AUC upstream prints.

## What runs

Upstream's `run.py` at commit `c84e031`, with one patch,
`patches/expose-scores.patch`. `run_experiment()` computes the score of every
node and the AUC over them, and returns only the AUC. The patch keeps the
vector and saves it, with the AUC at full precision, after upstream has
printed what it printed before. Five added lines; nothing PREM computes
changes.

Upstream reads `./dataset/<name>.mat`. `train_graflag.py` renders the
`bond_*` graph there with `graflag_runner.write_mat`: the adjacency made
symmetric, the features, and the labels as 0/1. Upstream's loader also reads a
`Class` field (node classes), one-hot encodes it and discards it. The `bond_*`
graphs carry no classes, so `Class` is written as one class for every node.
Upstream also caches the precomputed aggregates under `./cache/<name>.pickle`
and reloads them when the file exists; the script removes the cache before
each run, so a run never reads another graph's.

**Which nodes are scored.** All of them. PREM is unsupervised and
transductive: it trains on the whole graph without labels and scores every
node (`scored_split` `all_nodes`), as the other static node methods here do.

**Which checkpoint.** Upstream keeps the epoch with the lowest loss on the
matching pairs (the first of its three loss terms) and scores with it. That
choice reads no label.

## Parameters

The protocol runs one configuration on every graph: `run.py`'s argparse
defaults, `lr` 5e-4, `alpha` 0.3, `gamma` 0.4, 128 hidden units, `k` 2 hops,
1,500 epochs, no weight decay. These are also the README's Flickr setting. The
README lists other values for Cora, Citeseer, PubMed and ACM; they are not
used, because tuning per graph would need labels.

## The environment

torch 2.4.0 for CUDA 12.1 and DGL 2.4.0, the same steps as `huge_gad` (and
the same `install_dgl.py`). Upstream was tested under torch 1.12 and DGL 1.0;
the DGL calls it makes are unchanged in 2.4, and the build runs its whole
preprocessing on a 3-node graph.

## Needs a GPU, and memory quadratic in the nodes

`run_experiment()` calls `torch.cuda.reset_peak_memory_stats()` whatever the
device, so PREM cannot run on the CPU. The script refuses at once without
CUDA, rather than after preprocessing.

The Dataloader's `get_diag()` aggregates a dense N x N identity matrix on the
GPU. That is 32 GB for `bond_inj_flickr`'s 89,250 nodes, so PREM needs more
than that on such a graph.

## What the seed changes

`run_experiment()` seeds dgl, numpy, torch (CPU and CUDA) and Python's
`random`, and makes cuDNN deterministic, before the model is built. The seed
reaches the weight initialisation and the per-epoch shuffle. The train/val/test
split `load_mat()` draws with the unseeded `random.shuffle` is discarded and
used nowhere.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
