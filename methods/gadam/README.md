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

On the GPU two runs at one seed are not identical; on the CPU (`--no-gpu`)
they are. The difference is in the GPU kernels, which do not add in a fixed
order, not in the seeding.

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
