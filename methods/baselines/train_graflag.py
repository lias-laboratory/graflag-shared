#!/usr/bin/env python3
"""Reference detectors for static node anomaly detection.

Four detectors with no training loop and no GPU, the floor a graph anomaly
detector should clear on the same graph:

    random   uniform scores drawn from the seed: what learning nothing scores
    degree   the number of distinct neighbours; more neighbours, more anomalous
    iforest  scikit-learn's IsolationForest on the node features
    lof      scikit-learn's LocalOutlierFactor on the node features

Every score's direction is fixed here, before any result: an AUROC below 0.5
is published as it is, never flipped. Choosing the sign by looking at the
labels would be the same selection on test labels the benchmark refuses
everywhere else.

Like the PyGOD detectors (the BOND protocol), every detector here scores
every node of the graph it was given, and the published AUROC is over all
nodes. iforest and lof fit on the features of those same nodes and use no
label.
"""
from dataclasses import dataclass

import numpy as np

from graflag_runner import ResultWriter, evaluated_nodes, info, load_attributed_graph, params, paths, seed_all

DETECTORS = ("random", "degree", "iforest", "lof")


@dataclass
class Config:
    detector: str = "iforest"
    seed: int = 0
    n_estimators: int = 100
    n_neighbors: int = 20


def distinct_degree(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    """Distinct neighbours of each node, every edge read as undirected.

    A graph stored with both (u, v) and (v, u), and one that repeats a pair,
    give the same answer as the same graph stored once; a self-loop is not a
    neighbour.
    """
    src, dst = np.asarray(edge_index[0], dtype=np.int64), np.asarray(edge_index[1], dtype=np.int64)
    if src.size and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= num_nodes):
        raise ValueError(f"edge_index names a node outside 0..{num_nodes - 1}")
    keep = src != dst
    lo, hi = np.minimum(src[keep], dst[keep]), np.maximum(src[keep], dst[keep])
    pairs = np.unique(lo * num_nodes + hi)
    return (np.bincount(pairs // num_nodes, minlength=num_nodes)
            + np.bincount(pairs % num_nodes, minlength=num_nodes))


def features(data) -> np.ndarray:
    x = getattr(data, "x", None)
    if x is None:
        raise ValueError("the graph has no node features (data.x is None); "
                         "iforest and lof need them")
    if getattr(x, "is_sparse", False):
        x = x.to_dense()
    x = x.detach().cpu().numpy()
    if x.ndim != 2 or x.shape[0] != data.num_nodes:
        raise ValueError(f"data.x has shape {x.shape}, expected ({data.num_nodes}, d)")
    if not np.isfinite(x).all():
        raise ValueError("data.x holds non-finite values")
    return x


def score(config: Config, data) -> np.ndarray:
    """Higher means more anomalous, for every detector."""
    n = int(data.num_nodes)
    if config.detector == "random":
        return np.random.default_rng(config.seed).random(n)
    if config.detector == "degree":
        return distinct_degree(data.edge_index.cpu().numpy(), n).astype(np.float64)
    if config.detector == "iforest":
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(n_estimators=config.n_estimators, random_state=config.seed)
        x = features(data)
        model.fit(x)
        return -model.score_samples(x)
    if config.detector == "lof":
        from sklearn.neighbors import LocalOutlierFactor
        model = LocalOutlierFactor(n_neighbors=config.n_neighbors)
        model.fit(features(data))
        return -model.negative_outlier_factor_
    raise ValueError(f"_DETECTOR={config.detector!r}; expected one of {', '.join(DETECTORS)}")


def own_auc(scores: np.ndarray, truth: np.ndarray):
    """AUROC over the finite scores, the samples the evaluator keeps."""
    from sklearn.metrics import roc_auc_score
    keep = np.isfinite(scores)
    y = truth[keep]
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, scores[keep]))


def main():
    config = Config(**params(Config))
    if config.detector not in DETECTORS:   # before loading a graph that may be large
        raise ValueError(f"_DETECTOR={config.detector!r}; expected one of {', '.join(DETECTORS)}")
    seed_all(config.seed)
    p = paths()

    data = load_attributed_graph()
    node_ids, truth = evaluated_nodes(data)   # every node, or the labelled ones
    info(f"[INFO] detector {config.detector} on {p.data.name}: {data.num_nodes} nodes")

    scores = np.asarray(score(config, data), dtype=np.float64)
    if scores.shape != (int(data.num_nodes),):
        raise ValueError(f"{config.detector} returned {scores.shape} scores for "
                         f"{data.num_nodes} nodes")
    scores = scores[node_ids]
    auc = own_auc(scores, truth)
    info(f"[INFO] AUROC over {scores.size} of {data.num_nodes} nodes: {auc}")

    writer = ResultWriter()
    writer.save_scores(result_type="NODE_ANOMALY_SCORES", scores=scores.tolist(),
                       ground_truth=truth.tolist(), node_ids=node_ids.tolist())
    writer.add_metadata(
        method_name="baselines",
        dataset=p.data.name,
        method_parameters={"detector": config.detector, "seed": config.seed,
                           "n_estimators": config.n_estimators, "n_neighbors": config.n_neighbors},
        summary={
            "description": f"reference detector: {config.detector}",
            "dataset_info": {
                "name": p.data.name,
                "num_nodes": int(data.num_nodes),
                "num_edges": int(data.num_edges),
                "num_features": int(data.x.shape[1]) if getattr(data, "x", None) is not None else 0,
                "num_anomalies": int(truth.sum()),
                # Every node, as for the PyGOD detectors: nothing is held out
                # and no label is used to fit.
                "scored_split": ("all_nodes" if scores.size == int(data.num_nodes)
                                 else "labelled_nodes"),
                "scored_samples": int(scores.size),
            },
            "detector_info": {
                "auc_roc": auc,
                "distinct_scores": int(np.unique(scores[np.isfinite(scores)]).size),
                "non_finite_scores": int((~np.isfinite(scores)).sum()),
            },
        },
    )
    writer.finalize()


if __name__ == "__main__":
    main()
