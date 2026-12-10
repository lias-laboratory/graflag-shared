#!/usr/bin/env python3
"""Build one graph of the dynamic snapshot track: a cleaned edge stream cut
into snapshots, with anomalous edges injected into its test half.

    python3 build_snapshot_track.py --graph uci --raw ../uci/uci \
        --rate 0.05 --seed 0 --out .

Every snapshot method reads the same file, edges.csv, one row per edge in
stream order:

    src,dst,time,snapshot,label

src and dst are node ids 0..n-1, time is the raw timestamp, snapshot the
index of the snapshot the edge belongs to, label 1 for an injected edge and
0 otherwise. track.json records how it was built.

What it does, in order (benchmark/PROTOCOL.md, "Dynamic snapshot"):

1. Cleaning, as TADDY's 0_prepare_data.py: an edge is the unordered pair of
   its endpoints, self-loops are dropped, and only the first occurrence of a
   pair is kept, so every edge in the stream is a pair seen for the first
   time. Unlike TADDY, the stream is sorted by time first (stably): TADDY
   keeps file order for uci and digg, and digg's file has 24,901 times
   earlier than the line before. Nodes are numbered in the order of their
   raw ids, as np.unique does in TADDY.
2. Snapshots of SNAPSHOT_SIZE normal edges each, TADDY's sizes; there are
   round(m / size) of them and the last takes what is left. The first half
   of the snapshots (rounded down) is the training part, the rest the test
   part. Train holds no anomaly.
3. Injection, TADDY's anomaly_generation (itself NetWalk's): the whole
   cleaned graph is split into 42 clusters by spectral clustering; node
   pairs drawn uniformly at random are kept when their endpoints are in
   different clusters, they are not a self-loop and not an edge of the graph
   in either direction. floor(rate x the number of normal test edges) of
   them are inserted at uniformly random positions of the test stream, so
   rate 0.10 makes 1/11 of the scored edges anomalous, as in TADDY. Two
   departures from upstream, both corrections: TADDY looks a node's cluster
   up one index off (labels[x - 1], for nodes numbered from 0), and it can
   draw the same pair twice; here the lookup is direct and a pair is
   injected at most once.
4. An injected edge takes the snapshot and time of the normal edge it
   follows (the first test edge's, at the very start). The normal edges'
   snapshots do not depend on the rate, so one graph's three rates differ
   only in their anomalies.

The injected edges are edges of their snapshot like any other: a method that
builds an adjacency from the stream sees them. The *_snapshot copies built by
convert_to_strgnn.py keep them out of the adjacency, which lets a method
tell an anomaly by its absence.

The data seed fixes the injection, as BOND's files fix the static graphs'
anomalies: a run's seed changes the method, never the data.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SNAPSHOT_SIZE = {"uci": 1000, "digg": 6000, "btc_alpha": 1000, "btc_otc": 2000}
N_CLUSTERS = 42


def load_raw(graph, path):
    """(src, dst, time) arrays from the raw file, in file order."""
    if graph in ("uci", "digg"):
        raw = np.loadtxt(path, comments="%", dtype=float)
        if raw.ndim != 2 or raw.shape[1] < 4:
            raise SystemExit(f"[ERROR] {path}: expected 'source target weight time' rows")
        return raw[:, 0].astype(np.int64), raw[:, 1].astype(np.int64), raw[:, 3].astype(np.int64)
    if graph in ("btc_alpha", "btc_otc"):
        raw = np.loadtxt(path, delimiter=",", dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 4:
            raise SystemExit(f"[ERROR] {path}: expected 'source,target,rating,time' rows")
        return raw[:, 0].astype(np.int64), raw[:, 1].astype(np.int64), raw[:, 3].astype(np.int64)
    raise SystemExit(f"[ERROR] unknown graph {graph!r}; known: {sorted(SNAPSHOT_SIZE)}")


def clean(src, dst, time):
    """Sort by time (stably), make pairs unordered, drop self-loops and
    repeated pairs (first occurrence kept), number nodes 0..n-1."""
    order = np.argsort(time, kind="stable")
    u, v, t = src[order], dst[order], time[order]
    u, v = np.minimum(u, v), np.maximum(u, v)
    keep = u != v
    u, v, t = u[keep], v[keep], t[keep]
    _, first = np.unique(np.stack([u, v], axis=1), axis=0, return_index=True)
    first = np.sort(first)
    u, v, t = u[first], v[first], t[first]
    ids, inverse = np.unique(np.concatenate([u, v]), return_inverse=True)
    m = len(u)
    return inverse[:m], inverse[m:], t, len(ids)


def clusters(u, v, n, k, seed):
    """Spectral clustering of the undirected graph into k clusters."""
    import scipy.sparse as sp
    from sklearn.cluster import SpectralClustering

    adj = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)).tocsr()
    adj = ((adj + adj.T) > 0).astype(float)
    sc = SpectralClustering(n_clusters=k, affinity="precomputed", n_init=10,
                            assign_labels="discretize", random_state=seed)
    return sc.fit_predict(adj)


def fake_edges(u, v, n, labels, count, rng):
    """count distinct pairs (a < b) across clusters that are not edges."""
    existing = set(zip(u.tolist(), v.tolist()))
    out, seen = [], set()
    for _ in range(100):  # a draw of n_edges pairs at a time, as TADDY draws m
        a = rng.integers(0, n, size=max(len(u), count))
        b = rng.integers(0, n, size=len(a))
        for x, y in zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()):
            if x == y or labels[x] == labels[y] or (x, y) in existing or (x, y) in seen:
                continue
            seen.add((x, y))
            out.append((x, y))
            if len(out) == count:
                return np.array(out, dtype=np.int64).reshape(-1, 2)
    raise SystemExit(f"[ERROR] found {len(out)} of {count} cross-cluster non-edges in 100 draws")


def build(graph, raw_path, rate, seed, n_clusters=N_CLUSTERS, snapshot_size=None):
    size = snapshot_size or SNAPSHOT_SIZE[graph]
    u, v, t, n = clean(*load_raw(graph, raw_path))
    m = len(u)
    n_snap = max(2, int(m / size + 0.5))
    snap = np.minimum(np.arange(m) // size, n_snap - 1)
    n_train = n_snap // 2
    first_test = int(np.searchsorted(snap, n_train))
    n_test = m - first_test
    count = int(math.floor(rate * n_test + 1e-9))
    if count < 1:
        raise SystemExit(f"[ERROR] rate {rate} injects no edge into {n_test} test edges")

    labels = clusters(u, v, n, n_clusters, seed)
    rng = np.random.default_rng(seed)
    fakes = fake_edges(u, v, n, labels, count, rng)
    # Positions in the merged test stream (n_test normal + count injected).
    is_fake = np.zeros(n_test + count, dtype=bool)
    is_fake[rng.choice(n_test + count, size=count, replace=False)] = True
    # Each injected edge follows the normal edges before it; it takes the last
    # one's snapshot and time (the first test edge's when none precedes it).
    normals_before = np.cumsum(~is_fake) - (~is_fake)
    anchor = first_test + np.maximum(normals_before[is_fake] - 1, 0)

    def column(train_part):
        return np.concatenate([train_part[:first_test], np.empty(n_test + count, dtype=np.int64)])

    rows_u, rows_v, rows_t, rows_s = column(u), column(v), column(t), column(snap)
    rows_y = np.zeros(first_test + n_test + count, dtype=np.int64)
    tail = slice(first_test, None)
    for arr, normal, injected in ((rows_u, u[first_test:], fakes[:, 0]),
                                  (rows_v, v[first_test:], fakes[:, 1]),
                                  (rows_t, t[first_test:], t[anchor]),
                                  (rows_s, snap[first_test:], snap[anchor])):
        part = arr[tail]
        part[~is_fake] = normal
        part[is_fake] = injected
    rows_y[tail][is_fake] = 1

    info = {
        "graph": graph, "rate": rate, "data_seed": seed, "snapshot_size": size,
        "nodes": int(n), "normal_edges": int(m), "snapshots": int(n_snap),
        "train_snapshots": int(n_train), "first_test_snapshot": int(n_train),
        "train_edges": int(first_test), "test_normal_edges": int(n_test),
        "injected_edges": int(count), "clusters": int(n_clusters),
        "cross_cluster_check": bool(all(labels[a] != labels[b] for a, b in fakes)),
    }
    return np.stack([rows_u, rows_v, rows_t, rows_s, rows_y], axis=1), info


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graph", required=True, choices=sorted(SNAPSHOT_SIZE))
    ap.add_argument("--raw", required=True)
    ap.add_argument("--rate", required=True, type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    if not 0 < args.rate < 1:
        raise SystemExit(f"[ERROR] --rate must be in (0, 1), got {args.rate}")

    import scipy
    import sklearn

    rows, info = build(args.graph, args.raw, args.rate, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "edges.csv"
    np.savetxt(csv, rows, fmt="%d", delimiter=",", header="src,dst,time,snapshot,label", comments="")
    info.update(raw_sha256=sha256(args.raw), edges_sha256=sha256(csv),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    (out / "track.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[OK] {args.graph} rate {args.rate}: {info['normal_edges']} edges, {info['nodes']} nodes, "
          f"{info['snapshots']} snapshots ({info['train_snapshots']} train), "
          f"{info['injected_edges']} injected; wrote {csv}")


if __name__ == "__main__":
    main()
