# baselines

Four reference detectors for static node anomaly detection, selected with
`_DETECTOR`. They exist so a benchmark table can say what a graph anomaly
detector adds over detectors that learn nothing about the graph, or nothing
at all:

| `_DETECTOR` | Score (higher = more anomalous) | Draws from `_SEED` |
|---|---|---|
| `random` | uniform on [0, 1) | yes |
| `degree` | number of distinct neighbours, edges read as undirected, self-loops ignored | no |
| `iforest` | scikit-learn `IsolationForest(n_estimators=_N_ESTIMATORS)`, `-score_samples(x)` on the node features | yes |
| `lof` | scikit-learn `LocalOutlierFactor(n_neighbors=_N_NEIGHBORS)`, `-negative_outlier_factor_` on the node features | no |

**This is not an upstream integration.** No paper's code is fetched:
`iforest` and `lof` run scikit-learn's implementations (1.9.1, pinned), and
`random` and `degree` are defined in `train_graflag.py`. `SOURCE_CODE` points
at scikit-learn's outlier detection documentation, which is what runs.
BOND (Liu et al., NeurIPS 2022) included LOF and Isolation Forest on node
attributes in the same role, through PyOD.

## What is scored

Every node, as the seventeen PyGOD detectors do under the BOND protocol:
nothing is held out, `iforest` and `lof` fit on the features of the nodes
they score, and no label is used. `scored_split` is therefore `all_nodes`,
and `graflag verify` warns about it, as it does for every bond method.

**The direction of each score is fixed in advance.** An AUROC below 0.5 is
published as measured. Flipping a score whose AUROC came out low would be
choosing it by the test labels, which the benchmark does not allow anywhere.
Degree in particular has no obvious direction on organic labels.

`degree` and `lof` draw nothing, so `_SEED` does not change their scores and
`validation/seed_check.py` reports them as inert. That is by design, like
SCAN and Radar. `random` and `iforest` take the seed through NumPy and
`random_state`.

## Image

CPU only, from `python:3.12.4-slim`. torch 2.5.1, PyG 2.8.1, NumPy 2.5.5,
SciPy 1.18.1 and scikit-learn 1.9.1 are the versions installed in
`images/bond_base`, so the `.pt` graphs load into the same objects the PyGOD
detectors see. This method has its own image rather than a step in
`bond_base`: rebuilding `bond_base` reinstalls its unpinned torch and PyG
for all seventeen detectors.

## Verification

Run on 2026-12-03 (`benchmark/baselines/jobs.json`): the four detectors on
the eight `bond_*` graphs at seeds 0-4, and on the six generated graphs at
seed 0, 184 runs, each alone on its node (`graflag run --exclusive`, without
the GPU). All four gates:

- gate 1, `tests/`: passes;
- gate 2: all 184 runs completed, on all three nodes;
- gate 3: `graflag evaluate` ran on every run;
- gate 4: `graflag verify` failed nothing. Every run passed the score checks
  and the cross-check against the AUROC the script records, and warned once:
  `scored_split` is `all_nodes`, which is this method's protocol (above).

`validation/seed_check.py` found `degree` and `lof` giving one score vector at
every seed on all eight graphs, as designed, and `random` and `iforest` a
different one at every seed.

AUROC at seed 0 (`benchmark/tables.py` gives the mean and spread over seeds):

| Dataset | Nodes (anomalies) | `random` | `degree` | `iforest` | `lof` | Longest run | Peak RAM |
|---|---|---|---|---|---|---|---|
| `bond_disney` | 124 (6) | 0.4463 | 0.2585 | 0.4082 | 0.5240 | 6.1 s | 0.38 GB |
| `bond_books` | 1,418 (28) | 0.4928 | 0.4369 | 0.5443 | 0.3543 | 6.8 s | 0.39 GB |
| `bond_inj_cora` | 2,708 (138) | 0.4817 | 0.7309 | 0.3705 | 0.6988 | 6.5 s | 0.51 GB |
| `bond_weibo` | 8,405 (347) | 0.4811 | 0.2218 | 0.4558 | 0.5792 | 6.5 s | 0.46 GB |
| `bond_reddit` | 10,984 (366) | 0.4851 | 0.5561 | 0.5466 | 0.5715 | 6.6 s | 0.41 GB |
| `bond_enron` | 13,533 (5) | 0.5276 | 0.5463 | 0.3157 | 0.2552 | 6.4 s | 0.40 GB |
| `bond_inj_amazon` | 13,752 (694) | 0.5110 | 0.7183 | 0.5176 | 0.5558 | 7.0 s | 0.51 GB |
| `bond_inj_flickr` | 89,250 (4,414) | 0.4989 | 0.7355 | 0.4210 | 0.4170 | 20.9 s | 0.65 GB |

The running times are mostly the interpreter and imports: the smallest
generated graph (100 nodes) also takes 5.7 s.

Two things a reader should not mistake. Degree scores 0.72 to 0.74 on the
three graphs with injected anomalies, because BOND's structural anomalies are
injected as dense groups of nodes, and 0.22 to 0.44 on Books, Disney and
Weibo, where an anomaly usually has fewer neighbours than a normal node. Reading
low degree as anomalous there would score 1 minus those numbers, but the
direction is fixed in advance and not chosen by the result. Isolation Forest
scores below 0.5 at seed 0 on five of the eight graphs and LOF on three;
nothing here explains why, and the numbers are published as measured.

Earlier, locally and outside the image (torch 2.6.0, PyG 2.7.0, scikit-learn
1.7.2), each detector completed on `bond_inj_cora` and `bond_books` with the
published AUROC matching its own.
