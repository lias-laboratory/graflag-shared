"""The fraud track's graphs, read from their publishers' files.

Real fraud graphs label only some of their nodes: Elliptic knows 46,564 of its
203,769 transactions, DGraph-Fin 1,225,601 of its 3,700,550 users. The rest
stay in the graph, where a detector sees their features and edges, but no
score can be right or wrong on them. Each reader therefore returns a PyG
``Data`` whose ``y`` is 1 (fraud), 0 (not fraud) or -1 (no label), with a
boolean ``labelled_mask``; :func:`evaluated_nodes` turns the mask into the
nodes a method publishes.

Read in the container from the files as published (their sha256 is pinned in
each dataset's metadata.json), so no derived copy exists to go out of date.
In both, edges are undirected (each stored both ways, once): a detector sees
its neighbours whichever side recorded the link, as in the BOND graphs.
"""

UNLABELLED = -1


def _undirected(src, dst, num_nodes):
    """2 x E array: every pair both ways, once, self-loops dropped, sorted."""
    import numpy as np
    src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
    if src.size and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= num_nodes):
        raise ValueError(f"an edge names a node outside 0..{num_nodes - 1}")
    keep = src != dst
    src, dst = src[keep], dst[keep]
    key = np.unique(np.concatenate([src * num_nodes + dst, dst * num_nodes + src]))
    return np.stack([key // num_nodes, key % num_nodes])


def _data(x, src, dst, y):
    import numpy as np
    import torch
    from torch_geometric.data import Data
    if not np.isfinite(x).all():
        raise ValueError("the node features hold non-finite values")
    data = Data(x=torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                edge_index=torch.from_numpy(_undirected(src, dst, len(x))),
                y=torch.from_numpy(np.asarray(y, dtype=np.int64)))
    data.labelled_mask = data.y != UNLABELLED
    return data


def read_elliptic(data_dir):
    """Elliptic: a node is a Bitcoin transaction, in the features file's order.

    ``x`` is the 166 published columns, the time step (1 to 49) first.
    Class "1" is illicit, "2" licit, "unknown" unlabelled.
    """
    import csv
    import numpy as np
    table = np.loadtxt(data_dir / "elliptic_txs_features.csv", delimiter=",", dtype=np.float64)
    ids = table[:, 0].astype(np.int64)
    index = {int(t): i for i, t in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("elliptic_txs_features.csv repeats a transaction id")
    codes = {"1": 1, "2": 0, "unknown": UNLABELLED}
    y = np.full(len(ids), -9, dtype=np.int64)
    with open(data_dir / "elliptic_txs_classes.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            y[index[int(row["txId"])]] = codes[row["class"]]
    if (y == -9).any():
        raise ValueError(f"{int((y == -9).sum())} transactions are missing from elliptic_txs_classes.csv")
    with open(data_dir / "elliptic_txs_edgelist.csv", newline="") as fh:
        pairs = [(index[int(r["txId1"])], index[int(r["txId2"])]) for r in csv.DictReader(fh)]
    src, dst = np.asarray(pairs, dtype=np.int64).T
    return _data(table[:, 1:], src, dst, y)


def read_dgraphfin(data_dir):
    """DGraph-Fin: a node is a user of a lending platform.

    Class 1 is a fraudster, 0 a normal user; classes 2 and 3 are background
    users, unlabelled here. ``x`` is the 17 published features with their -1
    for a missing value kept. Edge types and timestamps are not carried.
    """
    import numpy as np
    with np.load(data_dir / "dgraphfin.npz") as z:
        x, y, edges = z["x"], z["y"].ravel(), z["edge_index"]
    if not np.isin(y, (0, 1, 2, 3)).all():
        raise ValueError(f"dgraphfin.npz has classes {np.unique(y).tolist()}, expected 0 to 3")
    return _data(x, edges[:, 0], edges[:, 1], np.where(y >= 2, UNLABELLED, y))


READERS = {"fraud_elliptic": read_elliptic, "fraud_dgraphfin": read_dgraphfin}


def evaluated_nodes(data):
    """(node_ids, truth): the nodes to publish and their 0/1 labels.

    Every node of a graph without ``labelled_mask``, any non-zero ``y`` an
    anomaly (BOND codes the anomaly type there). Otherwise the labelled nodes
    only. Raises when the mask and ``y`` disagree, so an unlabelled node can
    never be published as normal or as fraud.
    """
    import numpy as np
    y = np.asarray(data.y.cpu() if hasattr(data.y, "cpu") else data.y).ravel()
    mask = getattr(data, "labelled_mask", None)
    if mask is None:
        if (y < 0).any():
            raise ValueError("y holds negative labels but the graph has no labelled_mask")
        return np.arange(len(y)), (y != 0).astype(int)
    mask = np.asarray(mask.cpu() if hasattr(mask, "cpu") else mask).ravel().astype(bool)
    if mask.shape != y.shape or not np.isin(y[mask], (0, 1)).all() or (y[~mask] != UNLABELLED).any():
        raise ValueError("labelled_mask and y disagree: labelled nodes must be 0 or 1, the rest -1")
    return np.flatnonzero(mask), y[mask].astype(int)
