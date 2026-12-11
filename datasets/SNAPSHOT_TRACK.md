# The dynamic snapshot track's shared input

The snapshot methods (TADDY, StrGNN, AddGraph, DynWalk, GeneralDyG, GADY)
each came with their own copy of a graph, their own split and, for injected
anomalies, their own generator, so their published numbers could not be
compared (`benchmark/PROTOCOL.md`, "Dynamic snapshot"). The `snap_*` datasets
are one copy per graph and anomaly rate that every one of them is to read.
Each needs an adapter from this file to its own input, checked like any
other change to a method:

| Method | Reads the track | Adapter |
|---|---|---|
| TADDY | yes | `track_pickle()`: upstream's preprocessed pickle, written from the stream |
| StrGNN | yes | `graflag_runner.track_snapshot_split()`, training targets from `_WINDOW - 1` |
| AddGraph | yes | `graflag_runner.track_snapshot_split()`, every training snapshot a target |
| DynWalk | yes | fitted on the training snapshots, scores the test ones only (elsewhere it scores every row) |
| GeneralDyG | `btc_alpha`, `btc_otc` | `track_input.py`: upstream's own CSV; its fixed split (7,000 / 10,000 rows) is the track's |
| GADY | `uci`, `btc_alpha`, `btc_otc` | `write_track_data()`: the files `prepare_data.py` writes, node ids from 1 |
| NetWalk (`netwalk`, the authors' code) | yes | `prepare()`: the training snapshots seed the reservoir, each test snapshot is scored and then fed to it; not yet run on the cluster |
| the eight `dyglib_*` | yes, both regimes | `images/dyglib/train_graflag.py`: the stream itself, raw timestamps, node ids from 1 (`methods/DYGLIB.md`); in the organic regime a negative is the user with a random item, upstream's rule for its bipartite datasets; not yet run on the cluster |

On a three-node GPU cluster (2026-12-05), one smoke run each of TADDY,
StrGNN, AddGraph and DynWalk on `snap_uci_inj10` at seed 0 passed gates 2 to
4, every one publishing exactly the 7,521 test edges (683 injected) with
`scored_split` "test" (the methods' READMEs give their numbers).
GeneralDyG passed on `snap_btc_alpha_inj10` (2026-12-06, 7,836 test edges,
712 injected). GADY reads the track and, at seed 142, passed on
`snap_uci_inj10` (2026-12-10); at seed 0 it stops in its first epoch on
every input tried, upstream's own preparations included (its README).
`graflag_runner.load_track()`
is the one reader: it refuses a file whose sha256, header, node range,
snapshot order, labels or counts are not what `track.json` records, and a
pair that repeats in a track that does not record `repeated_pairs`. Only
the eight `dyglib_*` read the organic regime (below); every other adapter
calls `load_track()` without `repeated_pairs=True`, so the reader refuses
those datasets before the method starts.

## The file

`edges.csv`, one row per edge in stream order:

    src,dst,time,snapshot,label

`src < dst` are node ids from 0, `time` the raw timestamp, `snapshot` the
snapshot the edge belongs to, `label` 1 for an injected edge. `track.json`
records the counts, the data seed, the library versions and the sha256 of
the raw file and of `edges.csv`.

## How it is built

`build_snapshot_track.py`, once per graph and rate:

1. **Cleaning, as TADDY's.** An edge is the unordered pair of its endpoints;
   self-loops are dropped; only the first occurrence of a pair is kept, so
   every edge, normal or injected, is a pair seen for the first time. Ratings
   and weights are dropped. One change: the stream is sorted by time first.
   TADDY keeps file order for `uci` and `digg`, and `digg`'s file has 24,901
   times earlier than the line before.
2. **Snapshots of a fixed number of edges**, TADDY's sizes: 1,000 for `uci`
   and `btc_alpha`, 2,000 for `btc_otc`, 6,000 for `digg`. The first half of
   the snapshots, rounded down, is for training and holds no anomaly; the
   rest is the test part, and only it is scored.
3. **Injection, TADDY's generator** (`anomaly_generation`, itself NetWalk's):
   spectral clustering of the whole graph into 42 clusters; node pairs drawn
   at random, kept when their endpoints lie in different clusters and the
   pair is not an edge; `floor(rate x normal test edges)` of them inserted at
   random positions of the test stream. So rate 10% makes 1/11 of the scored
   edges anomalous, as in TADDY. Two corrections: TADDY looks a node's
   cluster up one index off (`labels[x - 1]` for nodes numbered from 0), and
   it can draw a pair twice.
4. **Snapshot and time of an injected edge**: those of the normal edge before
   it. A graph's normal edges, and their snapshots, are the same at every
   rate, so its three rates differ only in their anomalies.

The data seed (0) fixes the injection, as BOND's files fix the static
graphs' anomalies: a run's seed changes the method, never the data.

## The organic regime *(decided 2026-12-11, before any run)*

`PROTOCOL.md` names two regimes for Phase B, organic or injected. The organic
datasets are the three JODIE streams (`jodie_mooc`, `jodie_wikipedia`,
`jodie_reddit`), labelled by JODIE's `state_label`: 1 on a user's last
interaction before a state change (a ban on Wikipedia and Reddit, a dropout
on MOOC). Each labelled user has exactly one labelled interaction, and it is
always that user's last.

They cannot take the injected regime's cleaning. Keeping a pair's first
occurrence only would keep 18,257 of Wikipedia's 157,474 interactions and 81
of its 217 labels, and 178,443 of MOOC's 411,749 interactions and 2,114 of its
4,066 labels: the labels sit on repeat visits as often as on first ones. So
`build_organic_track.py` keeps every interaction:

1. **Every interaction, pairs repeating**, sorted by time (stably, the file's
   order breaking ties). Timestamps are JODIE's seconds, read exactly:
   whole on Wikipedia and MOOC; on Reddit to the millisecond, so its time
   column is in milliseconds (`time_unit_s` 0.001 in `track.json`; flooring
   to seconds would merge its 669,065 distinct times into 588,915).
2. **Users keep their ids, items follow them** (item i becomes users + i), so
   `src` is the user, `dst` the item and `src < dst` as in the file format.
3. **The label is `state_label`, as published**, wherever it falls,
   training snapshots included. No method reads it: a method that treats the
   training part as normal sees those interactions as normal, as it would any
   contamination.
4. **14 snapshots of equal size** by interaction count (the injected regime's
   number for uci, btc_alpha and digg), the first 7 for training, the rest
   the test part, every interaction of which is scored.
5. **No features.** JODIE's interaction features (172 for Wikipedia and
   Reddit, 4 for MOOC) stay in the raw file; the track gives every method
   structure and time only, in both regimes.

`track.json` records `"regime": "organic"` and `"repeated_pairs": true`, and
counts the labelled interactions as `test_anomalous_edges` and
`train_labelled_edges`. Nothing is random, so there is no data seed. The
organic datasets are a regime of their own in every table and rank test.

## Why one stream

An injected edge here is an edge of its snapshot like any other: whatever
adjacency a method builds from the stream contains it. The `*_snapshot`
copies (`convert_to_strgnn.py`, and StrGNN's own email data) keep the
injected edges out of the snapshot adjacency while every normal test edge is
in it. Asking whether a test edge is in its own snapshot's adjacency scored
AUROC 1.0000 on `uci_snapshot`, `btc_alpha_snapshot`, `btc_otc_snapshot`
and `email_snapshot`; AddGraph, which embeds that snapshot, gained about
0.03 AUROC from it (`methods/addgraph/README.md`). Those copies also keep
repeated pairs, and 39% of `uci_snapshot`'s normal test edges were already
edges a snapshot earlier, while no injected edge was.

## The datasets

| Dataset | Nodes | Normal edges | Snapshots (train) | Test normal | Injected | edges.csv sha256 |
|---|---|---|---|---|---|---|
| `snap_uci_inj01` | 1,899 | 13,838 | 14 (7) | 6,838 | 68 | `18a15778737a` |
| `snap_uci_inj05` | 1,899 | 13,838 | 14 (7) | 6,838 | 341 | `74c64d2f5e2a` |
| `snap_uci_inj10` | 1,899 | 13,838 | 14 (7) | 6,838 | 683 | `e85780e31260` |
| `snap_btc_alpha_inj01` | 3,783 | 14,124 | 14 (7) | 7,124 | 71 | `d10eba5649ef` |
| `snap_btc_alpha_inj05` | 3,783 | 14,124 | 14 (7) | 7,124 | 356 | `c04a404fa84a` |
| `snap_btc_alpha_inj10` | 3,783 | 14,124 | 14 (7) | 7,124 | 712 | `33089daa0f3b` |
| `snap_btc_otc_inj01` | 5,881 | 21,492 | 11 (5) | 11,492 | 114 | `91719d91fb6f` |
| `snap_btc_otc_inj05` | 5,881 | 21,492 | 11 (5) | 11,492 | 574 | `fe281cdc8029` |
| `snap_btc_otc_inj10` | 5,881 | 21,492 | 11 (5) | 11,492 | 1,149 | `6116ea80442b` |
| `snap_digg_inj01` | 30,360 | 85,155 | 14 (7) | 43,155 | 431 | `9489936961ff` |
| `snap_digg_inj05` | 30,360 | 85,155 | 14 (7) | 43,155 | 2,157 | `7bc8b3fe4f96` |
| `snap_digg_inj10` | 30,360 | 85,155 | 14 (7) | 43,155 | 4,315 | `3e58b20a2e43` |

Organic regime, built from the JODIE files by `build_organic_track.py` on the share (2026-12-11; Wikipedia and MOOC also built on a laptop, to the same sha256):

| Dataset | Nodes (users + items) | Interactions (pairs) | Snapshots (train) | Test interactions | Labelled in test (train) | edges.csv sha256 |
|---|---|---|---|---|---|---|
| `snap_wikipedia` | 9,227 (8,227 + 1,000) | 157,474 (18,257) | 14 (7) | 78,737 | 104 (113) | `95d4813f19e4` |
| `snap_mooc` | 7,144 (7,047 + 97) | 411,749 (178,443) | 14 (7) | 205,874 | 1,824 (2,242) | `3e8cbdffd7cc` |
| `snap_reddit` | 10,984 (10,000 + 984) | 672,447 (78,516) | 14 (7) | 336,223 | 265 (101) | `045ca7142507` |

Test normal plus injected is what a method scores. A graph's rows agree on
everything but the injected column, as step 4 says. The full sha256 is in
each `metadata.json`. scikit-learn warns that none of the four graphs is
connected, which is true of the graphs TADDY clusters as well.

Measured on a laptop (2026-12-05): `uci`, `btc_alpha` and `btc_otc` build
in seconds; `digg` in about 280 s, at a peak of 1.6 GB, per rate.

The build needs scikit-learn, which the cluster's manager does not have; the
files on its share were built here and copied, and their sha256 is in each
`metadata.json`. `tests/test_snapshot_track.py` checks the builder.
