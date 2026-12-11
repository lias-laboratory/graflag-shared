# jodie_reddit

Reddit from JODIE (Kumar, Zhang and Leskovec, KDD 2019): users' posts in subreddits over one month, as a
bipartite stream of user-item interactions with organic labels. `state_label`
is 1 on a user's last post before being banned, and 0 elsewhere.

The copy is Zenodo record 7213796, the data of "Towards Better Evaluation for
Dynamic Link Prediction" (Poursafaei et al., NeurIPS 2022 Datasets and
Benchmarks), which DyGLib reads; licence CC BY 4.0. The original page is
https://snap.stanford.edu/jodie/.

## Format

`reddit.csv`, JODIE's raw format: a header line, then one interaction per line,
`user_id,item_id,timestamp,state_label,` followed by the interaction's
features. Timestamps are seconds from the first interaction, in
non-decreasing order. User ids and item ids are numbered separately, each
from 0.

## As measured on the share (2026-12-10)

| | |
|---|---|
| interactions | 672,447 |
| users | 10,000 |
| items (subreddits) | 984 |
| distinct user-item pairs | 78,516 |
| interactions with state_label 1 | 366, one per labelled user |
| time span | 31.0 days |
| features per interaction | 172 (a post's text, as LIWC features) |

## Fetching

`graflag-data fetch jodie_reddit` downloads `reddit.zip` from Zenodo record 7213796
(326,784,735 bytes), checks it against the md5 the record publishes
(`archive_checksum`), extracts `reddit.csv` and checks that file against the pinned
`sha256`, which `graflag-data verify` checks again later. The archive's member is
Deflate64, which Python's `zipfile` cannot read: `graflag_data` then uses
`unzip`, `7z` or `bsdtar`, and stops with that message when none is installed.
The cluster's manager has none of them, so on 2026-12-10 the file was fetched
the same way on another machine, sent over and placed on the share only after
its sha256 matched the pin.

## Use in GraFlag

No method reads it yet. Turning it into snapshot-track graphs is open: the
track keeps each pair once, while these streams repeat pairs, and the label
sits on one interaction of a pair, not on the pair.
