# addgraph

AddGraph: Anomaly Detection in Dynamic Graph Using Attention-based Temporal GCN
(IJCAI 2019). Scores **edges** in a sequence of graph snapshots.

## This is a reimplementation, not upstream's code

`SOURCE_CODE` in the `.env` points at https://github.com/Ljiajie/Addgraph, and
that repository is the reference this integration was written from -- but none
of its code runs. `train_graflag.py` defines `SpGraphAttentionLayer`, `SpGAT`,
`HCA`, `GRUCell` and `ScoreNetwork` itself, and imports nothing from a clone.

The Dockerfile used to `git clone` that repository anyway, and the script
opened with `sys.path.insert(0, '/app/src/UCI_D_Addgraph/framwork')` -- a path
no import ever resolved against. Both are gone. What was downloaded was never
read, so removing it changes nothing about what runs, and leaving it in place
implied the results came from upstream's implementation when they do not.

Read any number this method produces as "our reading of AddGraph", not as a
reproduction of the paper's.

## Parameters

Declared as a `Config` dataclass in `train_graflag.py`; the `.env` supplies the
defaults and `--params NAME=value` overrides one. `results.json` records the
effective values under `metadata.method_parameters`.

`_GPU` is the GPU index and **-1 means CPU**, which is what `graflag run
--no-gpu` sets. It is read by `graflag_runner.device()`, not by the model.

`_TRAINING_RATIO` is only consulted when the dataset's `split.npz` carries no
`train_pos_id`/`test_pos_id` arrays; with them, the split's own snapshot
assignment is used and the ratio has no effect. Every `*_snapshot` dataset in
this repository carries them.

`_ANOMALY_RATE` used to be declared here. It was parsed, copied into the config
and never read -- anomalies are injected when the dataset is built, so nothing
the method does at run time could depend on it. A sweep over it produced
identical runs. It was removed rather than left to look meaningful.

## Datasets

`SUPPORTED_DATASETS=*_snapshot,snap_*`. On a `*_snapshot` dataset the loader
wants a snapshot series (`acc_graph.npy`) plus a train/test split
(`split.npz`); `sta_graph.npy`, the static graph, is deliberately not used.

On a `snap_*` dataset, the input every snapshot method is to share
(`datasets/SNAPSHOT_TRACK.md`), `load_track_data()` gets the same two from
`graflag_runner.track_snapshot_split()`: accumulated snapshots holding every
edge so far, the injected ones included, and a split whose targets are every
training edge, each against a random non-edge of its snapshot seeded by
`_SEED`, then the test part's normal and injected edges. The injected edges
are already in their snapshots there, so `injected_entries_added_to_adjacency`
is 0 and `dataset_info.track` records the graph, rate, data seed and the
file's sha256.

On a three-node GPU cluster (2026-12-05) one smoke run on `snap_uci_inj10`, at seed 0 with the defaults and alone on its node, passed gates 2 to 4: all 7,521
test edges scored (683 injected), `scored_split` "test", AUROC 0.7128 and
AUPRC 0.3250, 151 s, 2,678 MB, `graflag verify` 0 failed, 0 warned. A local
run on one 12 GB GPU gave 0.7093; AddGraph's GPU runs differ run to run (see
below).

## The injected edges are edges of their snapshot

The `*_snapshot` files (built by `datasets/convert_to_strgnn.py`, and StrGNN's
own email data) put every normal test edge into the snapshot adjacency
(`acc_*.npy`) and none of the injected ones. Asking whether a test edge is in
its own snapshot's adjacency separates the two classes completely: AUROC
1.0000 on `uci_snapshot`, `btc_alpha_snapshot`, `btc_otc_snapshot` and
`email_snapshot`, 0.9831 on its 5% variant. StrGNN cannot use this: it removes
the link between the two target nodes from every subgraph it extracts.
AddGraph can. It scores an edge from the attention embeddings of the snapshot
that holds the edge, and its margin loss teaches it that edges of the
adjacency are normal and non-edges are not. In the paper the anomalies are
edges of the snapshots they are scored in.

So `load_data()` puts each injected test edge (`test_neg`) into the adjacency
of its snapshot and, in a cumulative series, of every later one
(`add_injected_edges()`). `dataset_info.injected_entries_added_to_adjacency`
records how many entries that added: 108 on `uci_snapshot`, for 37 edges. The
training negatives stay non-edges, as sampled negatives are.

Measured with a local check on one 12 GB GPU (2026-12-05), at the defaults on
`uci_snapshot`, seeds 0 to 2:

| Adjacency | AUROC | AUPRC |
|---|---|---|
| as stored, before the fix | 0.8233, 0.8470, 0.8502 | 0.4863, 0.5060, 0.4794 |
| with the injected edges, the fix | 0.7992, 0.8160, 0.8199 | 0.4511, 0.4691, 0.4300 |

About 0.03 of AddGraph's AUROC came from the missing edges. The fix gives the
same adjacency, entry for entry, as a copy of the dataset with the injected
edges written in. Its scores differ from that copy's runs only as two runs of
one seed differ on this GPU (0.8000 and 0.7992 at seed 0).

The numbers recorded before 2026-12-05 come from the old behaviour:
`VERIFICATION.md`'s row on `email_snapshot`, and AUROC 0.8355 on
`uci_snapshot` in the cluster validation (`validation/results/coverage-final.md`).

After the fix, `benchmark/addgraph_fix/jobs.json` (2026-12-05) ran seeds 0 to
4 on three snapshot graphs at the defaults, each run alone on its node with a
GPU, on the image its first job built from the fixed code. All 15 runs
completed and passed `graflag verify` with 0 failed and 0 warned, and each
recorded injected entries added to the adjacency (108 on `uci_snapshot`, 54
on `btc_alpha_snapshot`, 56 on `email_snapshot`). AUROC and AUPRC are the
mean +- sd over the five seeds, from `graflag evaluate`; the run time is the
median and the memory the maximum, from the runner.

| Dataset | Test edges | AUROC | AUPRC | Run time | Peak memory |
|---|---|---|---|---|---|
| `uci_snapshot` | 777 | 0.8000 +- 0.0133 | 0.4206 +- 0.0126 | 64 s | 2,694 MB |
| `btc_alpha_snapshot` | 339 | 0.8468 +- 0.0240 | 0.6487 +- 0.0795 | 70 s | 2,691 MB |
| `email_snapshot` | 1,237 | 0.6419 +- 0.0164 | 0.0161 +- 0.0017 | 114 s | 2,684 MB |

Each seed gives a different score vector (`validation/seed_check.py`). On
`uci_snapshot` the five seeds range from 0.7822 to 0.8105, against 0.8355 for
the single cluster run before the fix. One more run at the `.env` default seed
(42), on the same image, for the paper's table (2026-12-10,
`exp__addgraph__uci_snapshot__20261210_140634`): AUROC 0.8099, AUPRC 0.4101,
67 s, 2,677 MB, `graflag verify` 0 failed and 0 warned. `btc_otc_snapshot` was left out: its
raw file is not on the cluster's share, and building it there would download
it.

## Scores

`result_type` is `EDGE_STREAM_ANOMALY_SCORES`. The score network returns a
plausibility in [0, 1], so the published score is `1 - plausibility`: higher
means more anomalous, which is the direction `graflag_evaluator` assumes.
Ground truth is the split's own labelling -- `test_pos` are normal, `test_neg`
are the injected anomalies.

Only the test edges are scored (`scored_split` is `test`): the published vector
is the final model's score for every edge of the split's test snapshots.
