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
GPU. That is 32 GB for `bond_inj_flickr`'s 89,250 nodes, so PREM is expected to
run out of GPU memory there. The protocol reports it as that, not as a score.

## What the seed changes

`run_experiment()` seeds dgl, numpy, torch (CPU and CUDA) and Python's
`random`, and makes cuDNN deterministic, before the model is built. The seed
reaches the weight initialisation and the per-epoch shuffle. The train/val/test
split `load_mat()` draws with the unseeded `random.shuffle` is discarded and
used nowhere.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 come from
the campaign on the cluster, `benchmark/static_recent/jobs.json` (2026-12-04):
seeds 0 to 4 on each graph, each run alone on its node, and seed 0 three more
times on `bond_inj_cora`. All 38 runs that completed passed gate 4 (0 failed;
the one warning on each is `scored_split` `all_nodes`, explained above).
AUROC and AUPRC are the mean +- sd over seeds 0 to 4, from `graflag evaluate`;
the run time is the median and the memory the maximum, from the runner.

| Dataset | Runs | AUROC | AUPRC | Run time | Peak memory (host / GPU) |
|---|---|---|---|---|---|
| `bond_books` | 5/5 | 0.4309 +- 0.0000 | 0.0165 +- 0.0000 | 19 s | 1,717 / 127 MB |
| `bond_disney` | 5/5 | 0.2977 +- 0.0078 | 0.0380 +- 0.0004 | 19 s | 1,715 / 111 MB |
| `bond_inj_cora` | 5/5 | 0.6877 +- 0.0063 | 0.1046 +- 0.0023 | 24 s | 1,743 / 257 MB |
| `bond_weibo` | 5/5 | 0.3735 +- 0.0269 | 0.0310 +- 0.0015 | 30 s | 1,762 / 707 MB |
| `bond_reddit` | 5/5 | 0.5461 +- 0.0016 | 0.0414 +- 0.0003 | 25 s | 1,740 / 1,037 MB |
| `bond_enron` | 5/5 | 0.6346 +- 0.0313 | 0.0008 +- 0.0001 | 27 s | 1,725 / 1,539 MB |
| `bond_inj_amazon` | 5/5 | 0.7767 +- 0.0043 | 0.4774 +- 0.0041 | 54 s | 1,772 / 1,641 MB |
| `bond_inj_flickr` | 0/5 | out of GPU memory | | | |

On `bond_inj_flickr` the cluster's hosts made the 32 GB dense identity that the
local check's host could not (below), and the GPU then refused it: `torch.OutOfMemoryError:
CUDA out of memory. Tried to allocate 29.68 GiB` on a 14.6 GiB GPU. The
protocol skipped the other four seeds.

On `bond_books` the five seeds give five different score vectors with the
same AUROC and AUPRC to four decimals.

**One seed, four runs.** Seed 0 ran four times on `bond_inj_cora`, on all
three nodes: four different score vectors, all with AUROC 0.6938 and AUPRC
0.1042, against a seed sd of 0.0063. The GPU's nondeterminism is below the
fourth decimal there. Seed 0 in the local check (below) gave the same AUROC
to four decimals on six of the seven graphs; on `bond_reddit` it gave 0.5459
against the cluster's 0.5443.

A local check (2026-12-04, one 12 GB GPU) built the image from this directory
and ran it under `graflag_runner` exactly as a service would, with no network
and the dataset mounted read-only. AUROC and AUPRC were computed with
scikit-learn from `results.json`. In every completed run they equal the AUC
upstream measured itself, to the last digit, so the published vector is the
one upstream scored. The run time and peak memory are the runner's.

| Dataset | Seed | Run time | Peak memory (host / GPU) | AUROC | AUPRC |
|---|---|---|---|---|---|
| `bond_books` | 0 | 7 s | 1,674 / 177 MB | 0.4309 | 0.0165 |
| `bond_disney` | 0 | 8 s | 1,664 / 161 MB | 0.2895 | 0.0376 |
| `bond_inj_cora` | 0 | 13 s | 1,740 / 307 MB | 0.6938 | 0.1042 |
| `bond_weibo` | 0 | 16 s | 1,728 / 757 MB | 0.4114 | 0.0330 |
| `bond_reddit` | 0 | 14 s | 1,738 / 1,087 MB | 0.5459 | 0.0411 |
| `bond_enron` | 0 | 15 s | 1,722 / 1,589 MB | 0.6612 | 0.0009 |
| `bond_inj_amazon` | 0 | 28 s | 1,795 / 1,691 MB | 0.7704 | 0.4792 |
| `bond_inj_flickr` | 0 | failed | -- | -- | -- |

On `bond_inj_flickr`, `get_diag()` asked for the dense identity it builds on
the CPU before moving it to the GPU: `DefaultCPUAllocator: can't allocate
memory: you tried to allocate 31862250000 bytes`, as expected above.

The seed: on `bond_books`, seed 0 run twice gave byte-identical score vectors,
and seed 1 gave a different vector (with the same AUROC to four decimals).
