# dyglib_dygformer

DyGFormer, a transformer over each node's first-hop interaction sequence, with neighbour co-occurrence features. Towards Better Dynamic Graph Learning: New Architecture and Unified Library (NeurIPS 2023), Yu et al., NeurIPS 2023 -- DyGLib's own paper.

This is DyGLib's own model: DyGLib is the code of the DyGFormer paper.

How a dyglib method is wired -- one image, the model chosen from
`METHOD_NAME`, trained on link prediction and scoring each test edge by how
unlikely it finds it -- is in [DYGLIB.md](../DYGLIB.md). This file is only
what is specific to this one.

## Parameters

DyGLib's defaults for a dataset its best-config table does not name
(`utils/load_configs.py`), so every dataset gets the same configuration.

| Key | Value |
|---|---|
| `_SEED` | `0` |
| `_GPU` | `0` |
| `_BATCH_SIZE` | `200` |
| `_LEARNING_RATE` | `0.0001` |
| `_WEIGHT_DECAY` | `0.0` |
| `_OPTIMIZER` | `Adam` |
| `_NUM_EPOCHS` | `100` |
| `_PATIENCE` | `20` |
| `_VAL_RATIO` | `0.15` |
| `_TIME_FEAT_DIM` | `100` |
| `_DROPOUT` | `0.1` |
| `_TIME_BUDGET_S` | `0` |
| `_NUM_LAYERS` | `2` |
| `_NUM_HEADS` | `2` |
| `_CHANNEL_EMBEDDING_DIM` | `50` |
| `_PATCH_SIZE` | `1` |
| `_MAX_INPUT_SEQUENCE_LENGTH` | `32` |

## Verification

Gate 1 is the contract suite (`tests/test_methods.py`). Gates 2 to 4 (run,
evaluation, `graflag verify`) passed on a three-node GPU cluster. The scores
belong to a benchmark that is not published yet, so they are not given here.

Before the cluster, checked locally on CPU against the
DyGLib clone at `SOURCE_REF` (2026-12-10, see [DYGLIB.md](../DYGLIB.md)): one
epoch on `snap_uci_inj10` completes and publishes exactly its 7,521 test edges,
683 of them injected. That is a check of the wiring, not a result.
