# GADAM

GADAM (Chen et al., ICLR 2024) detects anomalous nodes in two stages. A local
model, with no message passing, embeds each node with an MLP and learns to
tell a node's embedding from the mean of its own neighbours' (positive) and
from another node's (negative). The positive-pair score measures how
consistent a node is with its neighbourhood. The least consistent 5% of nodes
become pseudo-anomalies and the most consistent 30% pseudo-normals. A global
model then passes messages adaptively, weighted by that consistency, and
scores each node by its similarity to the centre of the pseudo-normals. A
node's anomaly score is `-(global score + local consistency)`. Nothing uses
the labels except the AUC upstream prints.

## What runs

Upstream's `run.py` at commit `5e77705`, with two patches.

`patches/expose-scores.patch`: `train_global()` computes every epoch's score
vector, prints its AUC, and returns the last epoch's numbers only. The patch
saves that last vector and its AUC after the loop. Two added lines; nothing
GADAM computes changes.

`patches/randint-size.patch`: **the committed code cannot run.** The local
model draws its negatives by shifting the node order (`idx_sample()` in
`utils.py`). The last commit to change code (2023-11-14) replaced an offset
per node, `torch.randint_like(idxes, low=1, high=n)`, with a single offset,
`torch.randint(low=1, high=n, device='cpu')`. That call has no `size`, which
`torch.randint` has never made optional, so the first local epoch raises
`TypeError` under any torch. The patch adds `size=(1,)`, which makes the call
mean what the commit evidently meant: one random offset per epoch, broadcast
over the nodes, so each node's negative is the node that many places later
and never the node itself. The commit two days earlier (`08340a3`) runs
unchanged and draws an offset per node; `run.py` and `model.py` are identical
in both, so the two differ only in this sampler. Which one produced the
paper's numbers is not recorded.

**The input is the authors' own conversion.** Upstream reads a DGL graph,
`./data/<name>.bin`, with `feat` and `label`. Its `utils.py` ships
`pyg_to_dgl`, which `train_graflag.py` calls on the `bond_*` graph. Upstream
also ships Reddit and Disney as `.bin` files in `data/data.rar`. Both equal
`pyg_to_dgl` of GraFlag's `bond_reddit` and `bond_disney`: the same edges in
the same order, the same features and labels (checked 2026-12-04; the
archive's Books could not be extracted). The conversion adds no reverse edges,
so Disney, which stores one direction, stays as the authors had it.

Upstream reads the label only for the AUC it prints, which sklearn computes
for two classes only, so `label` is written as GraFlag's 0/1 truth.

**Which nodes are scored.** All of them. GADAM is unsupervised and
transductive: it trains on the whole graph and scores every node
(`scored_split` `all_nodes`), as the other static node methods here do.

**Which epoch.** The last global epoch, as upstream reports. Upstream also
saves the lowest-loss checkpoint of each stage. It reloads the local one
before computing the embeddings, and never reloads the global one. The local
consistency scores, which pick the pseudo-labels and enter the final score,
are the ones the last local epoch's forward pass stored on the graph, not
the reloaded checkpoint's. No choice reads a label.

## Parameters

The protocol runs one configuration on every graph: `run.py`'s argparse
defaults, which are also the README's example command. Local stage: learning
rate 1e-3, 100 epochs. Global stage: learning rate 5e-4, 50 epochs. 64 hidden
units, no weight decay. The paper sets epochs and learning rates per dataset
(its Table 5); these defaults are its Cora and Citeseer row. Its Books row,
for instance, trains the global stage for 5 epochs at 1e-5, and its Reddit
row the local stage at 5e-4. Those are not used, because choosing them per
graph would need labels. `--dropout`, `--train-ratio` and `--patience` exist
on the command line, but no code reads them, so they are not exposed.

`--gpu` defaults to 1 upstream, a second GPU; here it is `_GPU=0`, and -1
runs on the CPU, which upstream supports.

## The environment

torch 2.4.0 for CUDA 12.1 and DGL 2.4.0, the same steps as `huge_gad` and
`prem` (and the same `install_dgl.py`), so the layers are shared. Upstream
names torch 1.12 and DGL for CUDA 11.6. The build runs both models on a
4-node graph. `pytorch_memlab` is installed because `run.py` imports it,
though it never uses it.

## What the seed changes

`seed_everything()` seeds Python's `random`, numpy and torch (CPU and CUDA)
and makes cuDNN deterministic, at the start of `main()`. The seed reaches the
weight initialisation and the negative sampling, a random cyclic shift of the
node order at each local epoch (see the patch above).

## One seed, more than one result on the GPU

On the GPU two runs at one seed are not identical: on `bond_books`, seed 0
twice gave AUROC 0.5929 and 0.5992, against 0.5337 at seed 1. On the CPU
(`--no-gpu`) the same two runs gave byte-identical vectors (0.5934), so the
difference is in the GPU kernels, which do not add in a fixed order, not in
the seeding. The campaign repeated seed 0 on Cora to measure that spread
beside the seed spread (PROTOCOL.md, "One seed gives one result"); see
Verification.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 come from
the campaign on the cluster, `benchmark/static_recent/jobs.json` (2026-12-04):
seeds 0 to 4 on each graph, each run alone on its node, and seed 0 three more
times on `bond_inj_cora`. All 43 runs completed and passed gate 4 (0 failed;
the one warning on each is `scored_split` `all_nodes`, explained above).
AUROC and AUPRC are the mean +- sd over seeds 0 to 4, from `graflag evaluate`;
the run time is the median and the memory the maximum, from the runner.

| Dataset | Runs | AUROC | AUPRC | Run time | Peak memory (host / GPU) |
|---|---|---|---|---|---|
| `bond_books` | 5/5 | 0.6002 +- 0.0639 | 0.0288 +- 0.0060 | 12 s | 1,982 / 115 MB |
| `bond_disney` | 5/5 | 0.7494 +- 0.0152 | 0.1463 +- 0.0141 | 12 s | 1,984 / 111 MB |
| `bond_inj_cora` | 5/5 | 0.9474 +- 0.0048 | 0.6384 +- 0.0197 | 13 s | 1,996 / 153 MB |
| `bond_weibo` | 5/5 | 0.2740 +- 0.0038 | 0.0267 +- 0.0003 | 13 s | 2,008 / 237 MB |
| `bond_reddit` | 5/5 | 0.5810 +- 0.0058 | 0.0497 +- 0.0022 | 13 s | 1,985 / 175 MB |
| `bond_enron` | 5/5 | 0.3608 +- 0.0169 | 0.0003 +- 0.0000 | 13 s | 1,974 / 177 MB |
| `bond_inj_amazon` | 5/5 | 0.9331 +- 0.0043 | 0.5242 +- 0.0114 | 14 s | 2,073 / 303 MB |
| `bond_inj_flickr` | 5/5 | 0.5974 +- 0.0084 | 0.0712 +- 0.0036 | 20 s | 2,353 / 835 MB |

**One seed, four runs.** Seed 0 ran four times on `bond_inj_cora`, on all
three nodes: four different score vectors, all with AUROC 0.9463 and AUPRC
0.6460, against a seed sd of 0.0048. On the cluster's GPUs the
nondeterminism stays below the fourth decimal there. Across GPUs it does not:
seed 0 in the local check (below) gave the cluster's AUROC to four decimals
only on `bond_disney`, and differed by up to 0.0038 on the injected graphs and
0.0177 on `bond_enron`, whose five anomalies make every swap in the ranking
count.

The five-seed means on Books and Reddit, 0.6002 and 0.5810, are close to the
paper's 0.5983 and 0.5809 (below), which come from its own five runs at its
per-dataset settings.

A local check (2026-12-04, one 12 GB GPU) built the image from this directory
and ran it under `graflag_runner` exactly as a service would, with no network
and the dataset mounted read-only. AUROC and AUPRC were computed with
scikit-learn from `results.json`. In every run they equal the AUC upstream
printed for its last epoch, to the last digit, so the published vector is the
one upstream scored. The run time and peak memory are the runner's.

| Dataset | Seed | Run time | Peak memory (host / GPU) | AUROC | AUPRC |
|---|---|---|---|---|---|
| `bond_books` | 0 | 6 s | 1,954 / 165 MB | 0.5929 | 0.0291 |
| `bond_disney` | 0 | 6 s | 1,954 / 161 MB | 0.7260 | 0.1345 |
| `bond_inj_cora` | 0 | 6 s | 1,972 / 203 MB | 0.9476 | 0.6166 |
| `bond_weibo` | 0 | 6 s | 2,006 / 281 MB | 0.2803 | 0.0271 |
| `bond_reddit` | 0 | 6 s | 1,932 / 225 MB | 0.5860 | 0.0500 |
| `bond_enron` | 0 | 6 s | 1,955 / 227 MB | 0.3649 | 0.0003 |
| `bond_inj_amazon` | 0 | 7 s | 2,056 / 353 MB | 0.9322 | 0.5200 |
| `bond_inj_flickr` | 0 | 10 s | 2,324 / 885 MB | 0.5869 | 0.0677 |

The paper (Table 1, the mean of five runs at its per-dataset settings)
reports AUROC 0.5983 on Books and 0.5809 on Reddit. Its Reddit is the copy
GraFlag stores (checked above); its Books could not be extracted to check. At
the code's defaults, seed 0 gives 0.5929 and 0.5860 here.
Its Cora, Citeseer and the other injected graphs are CoLA's injections, not
PyGOD's, so they are not compared.
