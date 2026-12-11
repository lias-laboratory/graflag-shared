# netwalk

NetWalk: A Flexible Deep Embedding Approach for Anomaly Detection in Dynamic
Networks (Yu, Cheng, Aggarwal, Zhang, Chen and Wang, KDD 2018), from the
authors' code at its last commit (`chengw07/NetWalk`, 2019-07-10). `dynwalk`
is the reimplementation of the same paper; both stay, and their rows are
labelled.

## What is upstream's and what is ours

Upstream's Python code is a demo of its email-Eu experiment rather than a
detector to point at a dataset: its loader shuffles the edges with a fixed
seed, which destroys their time order; its anomaly generator always injects
12 edges at test positions 200 to 299; and its seeds are fixed inside (24
for the reservoir, the walks and the initialiser). So `train_graflag.py`
replaces the demo's `static_process()` and keeps the three parts that are the
method, unchanged:

| Part | Upstream file |
|---|---|
| walk reservoir and its update | `src/framework/netwalk_update.py` |
| clique-embedding autoencoder, fitted and read by upstream's `getEmbedding` | `src/framework/Model.py`, `src/NetWalk_anomaly.py` |
| k-means scorers, the first snapshot's and the online one (the paper's eq. 15) | `src/framework/anomaly_detection.py`, `anomaly_detection_stream.py` |

The order is upstream's own. The initial embedding is fitted on walks over
the training snapshots and scores the first test snapshot. For each later
test snapshot, the reservoir and walks take the snapshot just scored, the
same autoencoder trains on the new walks, and the new embedding scores the
next snapshot. A snapshot is never scored by a model that has seen it. The
snapshots are the track's (`datasets/SNAPSHOT_TRACK.md`), where upstream cuts
fixed chunks of 100 edges. The hyperparameters are the values in upstream's
`static_process()` and its argparse defaults.

Two patches, under `patches/`, applied with `git apply`:

- `export-scores.patch`: both scorers compute each test edge's distance to
  its nearest centroid (`min_dist`) and return only its argsort. The patch
  returns `min_dist` as well, and that is the published score.
- `seed.patch`: the run's seed reaches the reservoir, the walks and the
  autoencoder's initialiser, where upstream fixes 24. The defaults are
  unchanged, so upstream's own entry points behave as before.

**No anomaly label reaches the method.** Upstream's scorers read a label
column only to print an AUC, and write into it when it holds one class; the
driver gives each call a fresh column of zeros. The track's labels are read
once the scores exist.

## What upstream does that a reader might not expect

Kept as upstream wrote them, and stated here because they shape the numbers:

- The online scorer re-clusters the *training* edges with the current
  embedding at every snapshot and blends the new centroids into the old ones
  (`alfa` 0.01). Test edges never enter the clustering.
- In that blend, the cluster sizes come from `Counter(...).values()`, in the
  order the labels were first met, not in label order, and a fresh k-means
  numbers its clusters independently of the previous one, so the centroids
  blended together need not be the same cluster.
- The walk update always draws walks of three nodes, whatever `walk_len`
  says; the driver refuses `WALK_LENGTH` other than 3 rather than let the
  autoencoder's reshape disagree with the walks.
- The walks are dense one-hot columns, one row per node: the walk matrix is
  nodes x (3 x walks). On `snap_uci_inj10` it has 1,899 rows and grows from
  71,640 to 110,580 columns over the test snapshots. At the start it is about
  4 GB on btc_alpha and 9 GB on btc_otc as 64-bit integers, and 288 GB on
  digg, which is beyond the 98 GB a run has: digg is expected to run out of
  memory.

## Environment

Python 3.7 and TensorFlow 1.15.5 (upstream asks for Python 3.6 and TF > 1.4,
and the code is TF 1 throughout), every package pinned. CPU only: run it with
`--no-gpu`, and `--exclusive` in a campaign, as DynWalk.

## Verification

Not yet run on the cluster: the image has not been built, and gates 2 to 4
wait for the snapshot track's campaign 2 to free the nodes. Gate 1 passes.

Checked locally (2026-12-10), without TensorFlow: the driver run on
`snap_uci_inj10` against the clone at `SOURCE_REF` with both patches applied,
with the autoencoder replaced by a random embedding and everything else
upstream's (reservoir, walks, one-hot matrices, both scorers). It scores the
seven test snapshots in order and publishes exactly the 7,521 test edges, 683
of them injected, with `scored_split` "test". With a random embedding the
AUC is 0.50, as it should be; that run checks the wiring and is not a result.
