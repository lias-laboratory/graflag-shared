"""PENminer (KDD 2020) under GraFlag: sPENminer's anomaly scores for each edge.

Upstream's code at a pinned commit, run unmodified as ``main.py -a True``,
the streaming anomaly variant the paper evaluates in Sec. 5.3.3. For each
update it forms the update's activity snippets, places each new one in a
random cut forest as the point (persistence, log10 frequency + 1), and scores
it by its collusive displacement.

At k_max = 1 an update has exactly one snippet, the edge itself under the ID
view, so upstream emits one score per edge, in stream order, with the time of
the update beside it. This script checks both against the input before
publishing: the count, and that the times upstream recorded are the stream's
own, edge by edge.

Upstream reads ``op,u,v,w,u_label,v_label,edge_label,...,timestamp``. Each edge
is written as an insertion (``1``) of weight 1 with node labels 0 (ignored
under the ID view) and one edge label for every edge. The edge label is part
of a snippet's identity, so the dataset's labels must not be in it; upstream
ships ``darpa_ip_without_labels`` for the same reason.
"""

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from graflag_runner import ResultWriter, info, params, paths, seed_all, upstream, warning

UPSTREAM = upstream("src")          # raises if the clone is missing
SRC = UPSTREAM / "src"
STREAM_NAME = "graflag_stream"      # upstream reads ../data/<name>.txt beside its code
OUTPUT = UPSTREAM / "output" / "online" / "id"


@dataclass
class Config:
    alpha: float = 1.0
    beta: float = 0.2
    gamma: float = 10.0
    num_trees: int = 10
    max_depth: int = 256
    seed: int = 0


def validate(config):
    for name in ("alpha", "beta", "gamma"):
        if not getattr(config, name) > 0:
            raise ValueError(f"_{name.upper()} must be > 0, got {getattr(config, name)}")
    if config.num_trees < 1:
        raise ValueError(f"_NUM_TREES must be >= 1, got {config.num_trees}")
    if config.max_depth < 1:
        raise ValueError(f"_MAX_DEPTH must be >= 1, got {config.max_depth}")
    if config.seed < 0:
        raise ValueError(f"_SEED must be >= 0, got {config.seed}")


def convert(data_file, out):
    """Write upstream's update rows; return the stream's timestamps."""
    times, prev = [], None
    with open(data_file) as src, open(out, "w") as dst:
        for lineno, line in enumerate(src, 1):
            fields = line.rstrip("\n").split(",")
            if len(fields) != 3:
                raise ValueError(f"{data_file}:{lineno}: expected source,destination,timestamp, "
                                 f"got {len(fields)} fields")
            s, d, t = fields
            ts = int(t)
            if prev is not None and ts < prev:
                raise ValueError(f"{data_file}:{lineno}: timestamp {ts} after {prev}; "
                                 "PENminer needs the stream sorted by time")
            prev = ts
            dst.write(f"1,{s},{d},1,0,0,0,{ts}\n")
            times.append(ts)
    return times


def main():
    import numpy as np

    config = Config(**params(Config))
    validate(config)
    seed_all(config.seed)

    p = paths()
    data_file, label_file = p.data / "Data.csv", p.data / "Label.csv"
    for required in (data_file, label_file):
        if not required.is_file():
            raise FileNotFoundError(
                f"{required} is missing. PENminer scores an edge stream and "
                f"{p.data.name} does not provide one in GraFlag's Data.csv / "
                "Label.csv form; nothing here can substitute for it.")
    truth = (np.loadtxt(label_file, dtype=float).ravel() > 0).astype(int)

    # Both directories are inside the container's copy of the clone; the
    # rewritten stream and upstream's .npy files never reach the share.
    stream = UPSTREAM / "data" / f"{STREAM_NAME}.txt"
    times = convert(data_file, stream)
    n_edges = len(times)
    info(f"[INFO] {p.data.name}: {n_edges} edges")
    if n_edges != truth.shape[0]:
        raise ValueError(f"{n_edges} edges but {truth.shape[0]} labels; every score "
                         "would be published against the wrong label.")
    shutil.rmtree(OUTPUT)
    OUTPUT.mkdir(parents=True)

    command = [sys.executable, "main.py", "-s", STREAM_NAME, "-a", "True",
               "-ms", "1", "-ws", "1", "-v", "id",
               "--alpha", repr(config.alpha), "--beta", repr(config.beta),
               "--gamma", repr(config.gamma),
               "-num_trees", str(config.num_trees), "-max_depth", str(config.max_depth),
               "-seed", str(config.seed), "--verbose", "False"]
    info(f"[INFO] sPENminer: {' '.join(command[1:])}")
    result = subprocess.run(command, cwd=SRC, capture_output=True, text=True)
    stdout = (result.stdout or "").strip()
    if stdout:
        info(stdout)
    if result.returncode != 0:
        raise RuntimeError(f"PENminer exited {result.returncode}: "
                           f"{(result.stderr or '').strip() or 'no stderr'}")
    # Upstream catches a RecursionError in the forest and prints only whether
    # the point is a leaf, then carries on. With --verbose False nothing else
    # it prints is a bare True/False, so each such line is one caught error.
    recursion_errors = sum(1 for line in stdout.splitlines() if line.strip() in ("True", "False"))
    if recursion_errors:
        warning(f"[WARN] upstream caught {recursion_errors} RecursionError(s) in its forest "
                "and carried on; recorded in the summary")

    found = {kind: sorted(OUTPUT.glob(f"{STREAM_NAME}_*_{kind}.npy"))
             for kind in ("anomaly_scores", "score_times")}
    for kind, files in found.items():
        if len(files) != 1:
            raise FileNotFoundError(f"expected one {kind} file from upstream in {OUTPUT}, found {len(files)}")
    scores = np.load(found["anomaly_scores"][0]).astype(float).ravel()
    score_times = np.load(found["score_times"][0]).ravel()

    if scores.shape[0] != n_edges:
        raise ValueError(f"PENminer gave {scores.shape[0]} scores for {n_edges} edges; at "
                         "k_max = 1 it scores each edge once, so they cannot be aligned.")
    if not np.array_equal(score_times.astype(np.int64), np.asarray(times, dtype=np.int64)):
        raise ValueError("the times upstream recorded with its scores are not the stream's, "
                         "edge by edge; the scores are not in stream order.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are not finite")

    writer = ResultWriter()          # defaults to $EXP
    writer.save_scores(result_type="EDGE_STREAM_ANOMALY_SCORES",
                       scores=scores.tolist(), ground_truth=truth.tolist())
    writer.add_metadata(method_name="penminer", summary={
        "dataset_info": {
            "dataset": p.data.name,
            # sPENminer fits nothing: each edge is scored from the forest and
            # the snippet statistics built by the edges before it.
            "scored_split": "all_edges",
            "scored_samples": int(scores.shape[0]),
            "anomalies": int(truth.sum()),
        },
        "training_info": {
            "variant": "sPENminer (anomaly)",
            "k_max": 1,
            "view": "id",
            "alpha": config.alpha,
            "beta": config.beta,
            "gamma": config.gamma,
            "num_trees": config.num_trees,
            "max_depth": config.max_depth,
            "seed": config.seed,
            "recursion_errors_caught_by_upstream": recursion_errors,
            # Upstream prints no AUC of its own.
        },
    })
    writer.finalize()
    info(f"[OK] Published {scores.shape[0]} edge scores ({int(truth.sum())} anomalous) from sPENminer")


if __name__ == "__main__":
    main()
