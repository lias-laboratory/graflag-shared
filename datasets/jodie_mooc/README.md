# jodie_mooc

MOOC from JODIE (Kumar, Zhang and Leskovec, KDD 2019): students' actions (such as viewing a video or submitting an answer) on the units of a massive open online course, as a
bipartite stream of user-item interactions with organic labels. `state_label`
is 1 on a student's last action before dropping out of the course, and 0 elsewhere.

The copy is Zenodo record 7213796, the data of "Towards Better Evaluation for
Dynamic Link Prediction" (Poursafaei et al., NeurIPS 2022 Datasets and
Benchmarks), which DyGLib reads; licence CC BY 4.0. The original page is
https://snap.stanford.edu/jodie/.

## Format

`mooc.csv`, JODIE's raw format: a header line, then one interaction per line,
`user_id,item_id,timestamp,state_label,` followed by the interaction's
features. Timestamps are seconds from the first interaction, in
non-decreasing order. User ids and item ids are numbered separately, each
from 0.

## As measured on the share (2026-12-10)

| | |
|---|---|
| interactions | 411,749 |
| users (students) | 7,047 |
| items (course units) | 97 |
| distinct user-item pairs | 178,443 |
| interactions with state_label 1 | 4,066, one per labelled student |
| time span | 29.8 days |
| features per interaction | 4 |

## Fetching

`graflag-data fetch jodie_mooc` downloads `mooc.zip` from Zenodo record 7213796
(7,597,555 bytes), checks it against the md5 the record publishes
(`archive_checksum`), extracts `mooc.csv` and checks that file against the pinned
`sha256`, which `graflag-data verify` checks again later.

## Use in GraFlag

No method reads it yet. Turning it into snapshot-track graphs is open: the
track keeps each pair once, while these streams repeat pairs, and the label
sits on one interaction of a pair, not on the pair.
