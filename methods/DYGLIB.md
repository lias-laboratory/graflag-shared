# The dyglib_* methods

Eight continuous-time dynamic graph models from
[DyGLib](https://github.com/yule-BUAA/DyGLib) (Yu et al., NeurIPS 2023), run
as unsupervised edge anomaly detectors on the snapshot track
(`datasets/SNAPSHOT_TRACK.md`):

| Method | Model | Kind |
|---|---|---|
| `dyglib_jodie` | JODIE | memory |
| `dyglib_dyrep` | DyRep | memory |
| `dyglib_tgn` | TGN | memory |
| `dyglib_tgat` | TGAT | sampled neighbours, attention |
| `dyglib_cawn` | CAWN | temporal walks |
| `dyglib_tcl` | TCL | sampled neighbours, transformer |
| `dyglib_graphmixer` | GraphMixer | sampled neighbours, MLP-mixer |
| `dyglib_dygformer` | DyGFormer | interaction sequences, transformer |

None of them is an anomaly detector by design. They are the general models
of the family GraFlag's continuous-time detectors (SLADE, GADY, GeneralDyG) belong
to, and a benchmark with only the detectors cannot say what their
detection-specific parts add over a general model trained on link prediction.

## How they are wired

**One image.** All eight declare `IMAGE=dyglib` and build
`images/dyglib/Dockerfile`, which clones DyGLib at the commit every `.env`
pins (`SOURCE_REF`). `images/dyglib/train_graflag.py` picks the model from
`METHOD_NAME`, as `graflag_bond` picks a PyGOD detector, so the image holds
nothing method-specific.

**What is upstream's and what is ours.** The models, the neighbour sampler,
the negative sampler, the early stopping and the link-prediction evaluation
are DyGLib's, imported from the clone unchanged. The script replaces
upstream's `train_link_prediction.py` only, for two reasons: its loader reads
DyGLib's own processed files, and its split removes 10% of the nodes from
training for an inductive test this benchmark does not run. The training
step is upstream's, with its per-model branches in one function.

**Input.** The snapshot track, read through `graflag_runner.load_track`,
which checks the file against its recorded sha256 and counts. Both regimes:
the injected one (unordered pairs, each once) and the organic one (the JODIE
streams, every interaction of a user with an item, pairs repeating, as in
DyGLib's own copies of those datasets), which the adapter reads with
`repeated_pairs=True`. Timestamps are
the raw ones, which a continuous-time model needs and the track keeps. The
track has no features, so every node and edge feature is zero, padded to
DyGLib's width of 172. Node ids move up by one, because DyGLib keeps 0 for
padding.

**Training, without anomaly labels.** Link prediction on the training
snapshots: each edge against one random negative, binary cross-entropy, as
upstream. The last `VAL_RATIO` (15%) of the training edges by time is held
out, and upstream's early stopping keeps the checkpoint with the best
validation link-prediction AP and AUC (`PATIENCE` 20, at most `NUM_EPOCHS`
100). Negatives for training are drawn from the nodes of the fit edges, and
for validation from the nodes of the training snapshots: nothing from the test
period. A negative keeps the positive edge's source and takes a random
destination. In the injected regime the pairs are unordered, so that
destination is drawn from either end, where upstream draws it from the
destination column only. In the organic regime the source is a user and the
destination an item, so it is drawn from the items, upstream's own rule for
its bipartite datasets; drawing from either end would mostly pair a user with
a user, which no interaction can be.
Every label the models see is zero; the track's anomaly labels are read only
after the scores exist, to be published beside them.

**Scoring.** Every test edge is scored once, in stream order, using only the
history before it (DyGLib's sampler takes neighbours with strictly earlier
timestamps). The anomaly score is minus the link predictor's logit: an edge
the trained model finds unlikely scores high. Injected edges stay in the
history of the edges after them, as they would in a live stream, and as they
do for every other method on the track. JODIE, DyRep and TGN keep a memory;
before scoring they replay the training edges with the best checkpoint, so
their memory at the first test edge is the one training ended with.

**Configuration.** DyGLib tunes a few settings per dataset
(`utils/load_configs.py`); of the track's graphs that table names UCI and the
three organic ones (Wikipedia, Reddit, MOOC), and the benchmark runs one
configuration per method on every dataset
(`benchmark/PROTOCOL.md`). Each `.env` therefore carries upstream's values
for a dataset the table does not name.

**Time budget.** `TIME_BUDGET_S` (0 by default) stops training before an
epoch that would not fit, judged by the slowest epoch so far, and scores with
the best checkpoint. A campaign under the 4 h limit sets it to the limit less
a margin for scoring, as for GeneralDyG and GADY.

**What is published.** `EDGE_STREAM_ANOMALY_SCORES` over exactly the test
edges, with the original node ids and timestamps; `scored_split` "test"; the
model's own AUC over the published scores for `graflag verify`; the epochs
run, why training stopped, and the best epoch with its validation link AP and
AUC.

## Checked locally (2026-12-10)

On CPU, with the DyGLib clone at `SOURCE_REF` and torch 2.6, on the
snapshot track's `snap_uci_inj10` (7,000 training edges, 7,521 test edges of
which 683 are injected):

- each of the eight models, one epoch: completes and publishes exactly the
  7,521 test edges with their 683 labels, in 3 s (JODIE) to 2 min (CAWN);
- each way training can end: the epoch limit (TGN, 100 epochs, best at 91),
  the time budget (GraphMixer, `TIME_BUDGET_S=60`: three epochs, scored and
  written in 57 s) and early stopping (TGN, `PATIENCE=2`: best epoch 8,
  stopped after 10);
- the contract tests check `images/dyglib/train_graflag.py` once per method
  (`script_path` in `tests/test_methods.py`): removing its `scored_split`
  fails all eight, and fails none without that resolution.

None of these is a result: the one-epoch AUCs mean nothing, and the image
itself (torch 2.4, CUDA) has not been built yet.

## Checked locally (2026-12-11), organic regime

On CPU, same clone, on `snap_wikipedia` built locally from the pinned
`wikipedia.csv` (78,737 training and 78,737 test interactions, 104 of the
test ones labelled): JODIE and TGN, one epoch each, complete in 32 s and 75 s
and publish exactly the 78,737 test interactions with their 104 labels. The
organic negative sampler drew no user among 20,000 negative destinations;
on `snap_uci_inj10` the injected one still draws from either end. Wiring
checks again, not results.
