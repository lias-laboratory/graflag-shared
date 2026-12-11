# jodie_wikipedia

Wikipedia from JODIE (Kumar, Zhang and Leskovec, KDD 2019): users' edits on Wikipedia pages over one month, as a
bipartite stream of user-item interactions with organic labels. `state_label`
is 1 on a user's last edit before being banned, and 0 elsewhere.

The copy is Zenodo record 7213796, the data of "Towards Better Evaluation for
Dynamic Link Prediction" (Poursafaei et al., NeurIPS 2022 Datasets and
Benchmarks), which DyGLib reads; licence CC BY 4.0. The original page is
https://snap.stanford.edu/jodie/.

`slade_wikipedia` is the same graph as SLADE's repository preprocessed it
(`ml_wikipedia.csv`: the same 157,474 interactions over the same 31 days,
ids renumbered, no features).

## Format

`wikipedia.csv`, JODIE's raw format: a header line, then one interaction per line,
`user_id,item_id,timestamp,state_label,` followed by the interaction's
features. Timestamps are seconds from the first interaction, in
non-decreasing order. User ids and item ids are numbered separately, each
from 0.

## As measured on the share (2026-12-10)

| | |
|---|---|
| interactions | 157,474 |
| users | 8,227 |
| items (pages) | 1,000 |
| distinct user-item pairs | 18,257 |
| interactions with state_label 1 | 217, one per labelled user |
| time span | 31.0 days |
| features per interaction | 172 (an edit's text, as LIWC features) |

## Fetching

`graflag-data fetch jodie_wikipedia` downloads `wikipedia.zip` from Zenodo record 7213796
(50,208,031 bytes), checks it against the md5 the record publishes
(`archive_checksum`), extracts `wikipedia.csv` and checks that file against the pinned
`sha256`, which `graflag-data verify` checks again later.

## Use in GraFlag

No method reads it yet. Turning it into snapshot-track graphs is open: the
track keeps each pair once, while these streams repeat pairs, and the label
sits on one interaction of a pair, not on the pair.
