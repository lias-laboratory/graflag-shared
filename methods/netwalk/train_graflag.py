"""NetWalk from the authors' code, driven on the snapshot track.

Upstream (chengw07/NetWalk) ships a demo of its email-Eu experiment, not a
detector to point at a dataset: its loader shuffles the edges, its generator
injects 12 edges at fixed positions, and its seeds are fixed inside. This
driver keeps the three parts that are the method and feeds them the track:

* the walk reservoir and its update (framework/netwalk_update.py),
* the clique-embedding autoencoder (framework/Model.py, fitted and read by
  upstream's own getEmbedding in NetWalk_anomaly.py),
* the k-means scorers, the first snapshot's and the online one
  (framework/anomaly_detection.py, framework/anomaly_detection_stream.py).

The order is upstream's: the initial embedding is fitted on walks over the
training snapshots and scores the first test snapshot; then for each later
test snapshot the reservoir and walks take the snapshot just scored, the same
autoencoder trains on them, and the new embedding scores the next one. A
snapshot is therefore always scored by a model that has not seen it. The
snapshots are the track's, not upstream's fixed 100-edge chunks.

Two patches, both under patches/: export-scores.patch returns the per-edge
distance to the nearest centroid, which both scorers compute and then drop
(they return only its argsort); seed.patch threads the run's seed to the
places upstream fixes 24 (reservoir, walks, initialiser), defaults unchanged.

The scorers read a label column to print an AUC, and write into it when it
holds one class; each call gets a fresh column of zeros, so no anomaly label
reaches them. The track's labels are read once the scores exist.
"""
from dataclasses import asdict, dataclass

import numpy as np

from graflag_runner import ResultWriter, info, is_track, load_track, params, paths, seed_all, upstream


@dataclass
class Config:
    seed: int = 24
    representation_size: int = 20
    walk_length: int = 3
    number_walks: int = 20
    epoch: int = 30
    batch_size: int = 40
    learning_rate: float = 0.01
    optimizer: str = "adam"
    rho: float = 0.5
    lamb: float = 0.0017
    beta: float = 1.0
    gama: float = 340.0
    corrupt_prob: float = 0.0
    k: int = 3
    alfa: float = 0.01


def prepare(track):
    """The track in upstream's terms: (n, initial edges, stream edges, test pieces).

    Node ids move up by one, because every upstream lookup is embedding[id - 1]
    and getOnehot() sizes its rows by the number of distinct nodes; a test
    piece is the stream positions of one test snapshot, in stream order.
    """
    src, dst = track["src"] + 1, track["dst"] + 1
    n = int(track["info"]["nodes"])
    present = np.unique(np.concatenate([src, dst]))
    if len(present) != n or present[0] != 1 or present[-1] != n:
        raise ValueError(f"node ids must be 1..{n} with every node on an edge: upstream's "
                         f"getOnehot() gives the walk matrix one row per distinct node")
    if len(set(zip(src.tolist(), dst.tolist()))) != len(src):
        raise ValueError("a pair appears twice in the stream; upstream's reservoir asserts "
                         "that an arriving edge is new")
    train = track["train"]
    stream = np.stack([src, dst], axis=1)
    test_snapshots = sorted(set(track["snapshot"][~train].tolist()))
    if len(test_snapshots) < 2:
        raise ValueError(f"{len(test_snapshots)} test snapshot(s): the online scorer needs a "
                         f"first snapshot and at least one after it")
    pieces = [np.flatnonzero(track["snapshot"] == k) for k in test_snapshots]
    return n, stream[train], stream, pieces, test_snapshots


def unlabelled(edges):
    """Upstream's synthetic_test shape, (src, dst, label), with a fresh zero column."""
    return np.column_stack([edges, np.zeros(len(edges), dtype=int)])


def main():
    run = paths()
    cfg = Config(**params(Config))
    if cfg.walk_length != 3:
        raise ValueError(f"WALK_LENGTH={cfg.walk_length}: upstream's walk update draws walks of "
                         f"three nodes whatever walk_len says, so the autoencoder's walk "
                         f"reshape would not match")
    if not is_track(run.data):
        raise ValueError(f"{run.data} is not a snapshot-track dataset (snap_*)")
    seed_all(cfg.seed)
    track = load_track(run.data)
    n, init_edges, stream, pieces, test_snapshots = prepare(track)
    info(f"[INFO] NetWalk on {run.dataset}: {n} nodes, {len(init_edges)} training edges, "
         f"{sum(len(p) for p in pieces)} test edges in {len(pieces)} snapshots")

    # Upstream's code, from the clone at SOURCE_REF (src/ inside the repository).
    upstream("src/src")
    import tensorflow as tf
    import framework.Model as MD
    from framework.anomaly_detection import anomaly_detection
    from framework.anomaly_detection_stream import anomaly_detection_stream
    from framework.netwalk_update import NetWalk_update
    from NetWalk_anomaly import getEmbedding

    tf.set_random_seed(cfg.seed)
    test_edges = stream[np.concatenate(pieces)]
    # The tuple form takes (test with a label column, train); its own 100-edge
    # chunking of the test edges is not used: the loop below feeds the
    # track's snapshots to the same reservoir.
    netwalk = NetWalk_update((unlabelled(test_edges), init_edges), walk_per_node=cfg.number_walks,
                             walk_len=cfg.walk_length, init_percent=0.5, snap=len(test_edges),
                             seed=cfg.seed)
    model = MD.Model(tf.nn.sigmoid, [n, cfg.representation_size], cfg.walk_length, n, cfg.gama,
                     cfg.lamb, cfg.beta, cfg.rho, cfg.epoch, cfg.batch_size, cfg.learning_rate,
                     cfg.optimizer, [cfg.corrupt_prob], seed=cfg.seed)
    writer = ResultWriter()

    scores = np.full(len(stream), np.nan)
    embedding = getEmbedding(model, netwalk.getInitWalk(), n)
    _, _, n0, c0, _, _, dist = anomaly_detection(embedding, init_edges, unlabelled(stream[pieces[0]]), cfg.k)
    scores[pieces[0]] = dist
    writer.spot("snapshots", snapshot=test_snapshots[0], edges=len(pieces[0]), mean_distance=float(np.mean(dist)))
    info(f"[INFO] Test snapshot {test_snapshots[0]} scored with the initial embedding")
    for prev, piece, snapshot in zip(pieces, pieces[1:], test_snapshots[1:]):
        walks = netwalk.walk_update.update(stream[prev])
        embedding = getEmbedding(model, netwalk.getOnehot(walks), n)
        _, _, n0, c0, _, _, dist = anomaly_detection_stream(
            embedding, init_edges, unlabelled(stream[piece]), cfg.k, cfg.alfa, n0, c0)
        scores[piece] = dist
        writer.spot("snapshots", snapshot=snapshot, edges=len(piece), mean_distance=float(np.mean(dist)))
        info(f"[INFO] Test snapshot {snapshot} scored after updating on the one before")

    test = ~track["train"]
    published = scores[test]
    if not np.isfinite(published).all():
        raise RuntimeError(f"{int((~np.isfinite(published)).sum())} of {len(published)} test edges "
                           f"have no finite score")
    labels = track["label"][test].astype(int)
    from sklearn.metrics import roc_auc_score
    # The method's own AUC over exactly the published scores, for graflag verify.
    test_auc = float(roc_auc_score(labels, published))

    writer.save_scores(
        result_type="EDGE_STREAM_ANOMALY_SCORES",
        scores=published.tolist(),
        edges=np.stack([track["src"][test], track["dst"][test]], axis=1).tolist(),
        timestamps=track["time"][test].tolist(),
        ground_truth=labels.tolist(),
    )
    writer.add_metadata(
        exp_name=run.experiment,
        method_name="NetWalk",
        dataset=run.dataset,
        method_parameters=asdict(cfg),
        summary={
            "test_auc": test_auc,
            "score": "distance of the edge's Hadamard code to the nearest k-means centroid",
            "dataset_info": {
                "scored_split": "test",
                "scored_samples": int(test.sum()),
                "test_snapshots": test_snapshots,
                "training_edges": int(len(init_edges)),
                "input": "snapshot track",
                "track": {k: track["info"][k] for k in ("graph", "rate", "data_seed", "edges_sha256")},
            },
        },
    )
    info(f"[OK] {len(published)} test edges scored (own AUC {test_auc:.4f}); "
         f"results written to {writer.finalize()}")


if __name__ == "__main__":
    main()
