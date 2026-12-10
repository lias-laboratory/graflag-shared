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
snapshot order, labels or counts are not what `track.json` records.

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

Test normal plus injected is what a method scores. A graph's rows agree on
everything but the injected column, as step 4 says. The full sha256 is in
each `metadata.json`. scikit-learn warns that none of the four graphs is
connected, which is true of the graphs TADDY clusters as well.

Measured on a laptop (2026-12-05): `uci`, `btc_alpha` and `btc_otc` build
in seconds; `digg` in about 280 s, at a peak of 1.6 GB, per rate.

The build needs scikit-learn, which the cluster's manager does not have; the
files on its share were built here and copied, and their sha256 is in each
`metadata.json`. `tests/test_snapshot_track.py` checks the builder.
