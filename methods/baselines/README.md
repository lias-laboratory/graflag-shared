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

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.
