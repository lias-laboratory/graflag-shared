"""GeneralDyG's input CSV, written from a snapshot-track dataset.

Upstream's generate_datasets.py reads ``{dir_data}/{data_set}_0.5_0.{neg}.csv``
with columns ``id,u,i,label``, and its CSVs come from TADDY's protocol, the one
the track follows (datasets/SNAPSHOT_TRACK.md in graflag-shared): one row per
edge in stream order, ``id`` the row number, nodes numbered from 0, the
training rows first and without anomalies, injected edges labelled 1.

Kept apart from train_graflag.py so it can be tested without torch or the
upstream clone; it needs numpy and pandas only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Upstream's DygDataset trains on the first split_indices rows and tests on the
# rest (datasets.py:71-74), and generate_datasets.py sets max_mask_len (:43-46)
# for these two graphs alone: any other name has neither and fails there.
UPSTREAM_SPLIT = {"btc_alpha": 7000, "btc_otc": 10000}

# The CSV name's ``0.{neg}`` part for each injection rate the track builds.
NEG_OF_RATE = ((0.01, "01"), (0.05, "05"), (0.1, "1"))


def write_track_csv(track, out_dir):
    """Write upstream's CSV for ``track`` into ``out_dir``; return (data_set, neg, path).

    ``track`` is what graflag_runner.load_track returns. Refuses a graph
    upstream has no settings for, a rate it has no file name for, and a
    training part that is not exactly the rows upstream trains on: a split in
    another place would train on test edges or test on training ones, and
    nothing downstream would notice.
    """
    graph, rate = track["info"]["graph"], float(track["info"]["rate"])
    if graph not in UPSTREAM_SPLIT:
        raise ValueError(f"GeneralDyG's upstream code splits and samples only "
                         f"{', '.join(sorted(UPSTREAM_SPLIT))}; the track's graph is {graph!r}")
    neg = next((name for r, name in NEG_OF_RATE if abs(r - rate) < 1e-9), None)
    if neg is None:
        raise ValueError(f"no upstream file name for the anomaly rate {rate}; "
                         f"known: {', '.join(str(r) for r, _ in NEG_OF_RATE)}")
    train = np.asarray(track["train"], dtype=bool)
    n_train = int(train.sum())
    if n_train != UPSTREAM_SPLIT[graph] or not train[:n_train].all():
        raise ValueError(f"upstream trains on the first {UPSTREAM_SPLIT[graph]} rows of {graph}; "
                         f"the track's training part is {n_train} rows"
                         f"{'' if train[:n_train].all() else ', and not all of them first'}")
    path = Path(out_dir) / f"{graph}_0.5_0.{neg}.csv"
    pd.DataFrame({"id": np.arange(len(train)), "u": track["src"], "i": track["dst"],
                  "label": track["label"]}).to_csv(path, index=False)
    return graph, neg, path
