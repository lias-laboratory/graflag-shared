"""SedanSpot (ICDM 2018) under GraFlag.

Unsupervised anomaly detection in edge streams. The program is upstream's,
built with upstream's Makefile and run unmodified: this script only rewrites
the dataset into the five columns upstream reads, runs the binary, and
publishes the score it prints for each edge, in stream order.

Upstream reads ``time,source,destination,weight,label`` sorted by time.
GraFlag stores ``source,destination,timestamp`` in ``Data.csv`` and the labels
apart in ``Label.csv``; every edge is written with weight 1 and label ``-``,
upstream's "no label", so the labels never reach the program (it does not read
them anyway: ``Edge::label`` is parsed and never used).
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from graflag_runner import ResultWriter, info, params, paths, seed_all, upstream

UPSTREAM = upstream("src")          # raises if the clone is missing
BINARY = UPSTREAM / "bin" / "SedanSpot"
INT32_MAX = 2 ** 31 - 1             # upstream parses the time with stoi()


@dataclass
class Config:
    sample_size: int = 10000
    num_walks: int = 100
    restart_prob: float = 0.15
    directed: bool = True
    seed: int = 42


def validate(config):
    if config.sample_size < 1:
        raise ValueError(f"_SAMPLE_SIZE must be >= 1, got {config.sample_size}")
    if config.num_walks < 1:
        raise ValueError(f"_NUM_WALKS must be >= 1, got {config.num_walks}")
    # std::geometric_distribution needs 0 < p <= 1; outside it the program's
    # behaviour is undefined rather than an error.
    if not 0 < config.restart_prob <= 1:
        raise ValueError(f"_RESTART_PROB must be in (0, 1], got {config.restart_prob}")
    if config.seed < 0:
        raise ValueError(f"_SEED must be >= 0, got {config.seed}")


def convert(data_file, out):
    """Write upstream's five columns; return the number of edges.

    Upstream batches edges by timestamp and weighs its reservoir by the gap
    since the previous one. An edge earlier than the one before it would give
    a negative gap, which upstream does not check: it would silently invert
    that batch's sampling priority. So an unsorted stream is refused here.
    """
    n, prev = 0, None
    with open(data_file) as src, open(out, "w") as dst:
        for lineno, line in enumerate(src, 1):
            fields = line.rstrip("\n").split(",")
            if len(fields) != 3:
                raise ValueError(f"{data_file}:{lineno}: expected source,destination,timestamp, "
                                 f"got {len(fields)} fields")
            s, d, t = fields
            ts = int(t)
            if not 0 <= ts <= INT32_MAX:
                raise ValueError(f"{data_file}:{lineno}: timestamp {ts} does not fit upstream's int")
            if prev is not None and ts < prev:
                raise ValueError(f"{data_file}:{lineno}: timestamp {ts} after {prev}; "
                                 "SedanSpot needs the stream sorted by time")
            prev = ts
            dst.write(f"{ts},{s},{d},1,-\n")
            n += 1
    return n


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
                f"{required} is missing. SedanSpot scores an edge stream and "
                f"{p.data.name} does not provide one in GraFlag's Data.csv / "
                "Label.csv form; nothing here can substitute for it.")
    if not BINARY.is_file():
        raise FileNotFoundError(f"{BINARY} is missing: the image did not build upstream. "
                                "The Dockerfile's `test -x` should have failed the build first.")

    truth = (np.loadtxt(label_file, dtype=float).ravel() > 0).astype(int)

    # The converted stream and the score file stay in the container: they are
    # the dataset rewritten and the published vector as text, and neither
    # belongs on the share.
    with tempfile.TemporaryDirectory() as tmp:
        stream, score_file = Path(tmp) / "stream.csv", Path(tmp) / "scores.txt"
        n_edges = convert(data_file, stream)
        info(f"[INFO] {p.data.name}: {n_edges} edges")
        if n_edges != truth.shape[0]:
            raise ValueError(f"{n_edges} edges but {truth.shape[0]} labels; every score "
                             "would be published against the wrong label.")

        command = [str(BINARY), "--input", str(stream), "--delimiter", ",",
                   "--directed", "1" if config.directed else "0",
                   "--sample-size", str(config.sample_size),
                   "--num-walks", str(config.num_walks),
                   "--restart-prob", repr(config.restart_prob),
                   # srand(seed + 1): glibc reads srand(0) as srand(1), so the
                   # seed itself would make seeds 0 and 1 the same run.
                   "--seed", str(config.seed + 1)]
        info(f"[INFO] SedanSpot: {' '.join(command[1:])}")
        with open(score_file, "w") as out:
            result = subprocess.run(command, stdout=out, stderr=subprocess.PIPE, text=True)
        timing = (result.stderr or "").strip()
        if timing:
            info(timing)        # upstream's own sampling/scoring/updating times
        if result.returncode != 0:
            raise RuntimeError(f"SedanSpot exited {result.returncode}: {timing or 'no stderr'}")
        scores = np.loadtxt(score_file, dtype=float, ndmin=1)

    if scores.shape[0] != n_edges:
        raise ValueError(f"SedanSpot printed {scores.shape[0]} scores for {n_edges} edges; "
                         "the program stopped early.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are not finite")

    warmup = min(config.sample_size, n_edges)
    writer = ResultWriter()          # defaults to $EXP
    writer.save_scores(result_type="EDGE_STREAM_ANOMALY_SCORES",
                       scores=scores.tolist(), ground_truth=truth.tolist())
    writer.add_metadata(method_name="sedanspot", summary={
        "dataset_info": {
            "dataset": p.data.name,
            # SedanSpot fits nothing: each edge is scored from the sample of
            # the edges before it, so the whole stream is scored, as for MIDAS.
            "scored_split": "all_edges",
            "scored_samples": int(scores.shape[0]),
            "anomalies": int(truth.sum()),
        },
        "training_info": {
            "sample_size": config.sample_size,
            "num_walks": config.num_walks,
            "restart_prob": config.restart_prob,
            "directed": config.directed,
            "seed": config.seed,
            "srand": config.seed + 1,
            # Upstream scores 0 until its reservoir is full. These edges are
            # published as the program scored them; their anomalies count.
            "warmup_edges": warmup,
            "warmup_anomalies": int(truth[:warmup].sum()),
            # Upstream prints no AUC of its own, so there is none to record:
            # graflag verify will warn that it cannot cross-check one.
        },
    })
    writer.finalize()
    info(f"[OK] Published {scores.shape[0]} edge scores ({int(truth.sum())} anomalous) "
         f"from SedanSpot; the first {warmup} are its warm-up zeros")


if __name__ == "__main__":
    main()
