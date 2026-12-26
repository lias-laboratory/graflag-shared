"""TAM (NeurIPS 2023) under GraFlag: upstream's train.py, scoring every node.

TAM scores a node by its local affinity, the mean similarity of its embedding
to its neighbours'; anomalies are expected to be less affiliated with their
neighbours. It learns the embeddings with a two-layer GCN that maximises that
affinity, on graphs from which the edges joining the most dissimilar nodes are
removed, K times in a row, with T models per truncation. The published score
is upstream's, 1 - min-max(affinity) averaged over every model, after the last
truncation. Nothing reads the labels except the AUC upstream prints.

Upstream reads ``./data/<name>.mat`` from its working directory. The bond_*
graph is rendered there with ``graflag_runner.write_mat`` (``Network``,
``Attributes``, ``Label``), which is every field train.py uses. train.py then
runs with three patches: the GPU it hardcodes, the seeding it comments out,
and the score vector it drops (see patches/).
"""

import subprocess
import sys
from dataclasses import dataclass

from graflag_runner import (ResultWriter, info, load_attributed_graph, params, paths,
                            seed_all, upstream, write_mat)

UPSTREAM = upstream("src")          # raises if the clone is missing
STAGED = "graflag"                  # upstream reads ./data/<name>.mat
# What patches/expose-scores.patch makes train.py write into its working directory.
WRITTEN = ("graflag_scores.npy", "graflag_auc.txt")


@dataclass
class Config:
    cutting: int = 4
    n_tree: int = 3
    lamda: int = 0
    embedding_dim: int = 128
    weight_decay: float = 0.0
    seed: int = 0


def validate(config):
    for name in ("cutting", "n_tree", "embedding_dim"):
        if getattr(config, name) < 1:
            raise ValueError(f"_{name.upper()} must be >= 1, got {getattr(config, name)}")
    # train.py declares --lamda as an int, so 0.5 cannot be passed.
    if config.lamda < 0:
        raise ValueError(f"_LAMDA must be >= 0, got {config.lamda}")
    if config.weight_decay < 0:
        raise ValueError(f"_WEIGHT_DECAY must be >= 0, got {config.weight_decay}")
    if config.seed < 0:
        raise ValueError(f"_SEED must be >= 0, got {config.seed}")


def dense_gpu_bytes(n_nodes, n_tree):
    """A lower bound on what train.py holds on the GPU at once.

    adj, raw_adj and all_cut_adj (n_tree copies of raw_adj) are dense float32
    N x N tensors, all on the GPU when graph_nsgt() runs; it adds two more.
    """
    return (2 + n_tree) * n_nodes * n_nodes * 4


def main():
    import numpy as np
    import torch

    config = Config(**params(Config))
    validate(config)
    seed_all(config.seed)

    # train.py builds its models only when CUDA is available, then indexes
    # them, and its truncation step calls .cuda() unconditionally.
    if not torch.cuda.is_available():
        raise RuntimeError("TAM requires CUDA: train.py creates its models only when "
                           "torch.cuda.is_available(), which is False here. Run it with a GPU.")

    p = paths()
    data = load_attributed_graph(p.data)
    truth = (data.y.cpu().numpy().ravel() > 0).astype(int)
    n_nodes = int(data.num_nodes)
    if truth.shape[0] != n_nodes:
        raise ValueError(f"{truth.shape[0]} labels for {n_nodes} nodes")
    info(f"[INFO] {p.data.name}: {n_nodes} nodes, {int(data.edge_index.shape[1])} edges, "
         f"{int(data.x.shape[1])} features, {int(truth.sum())} anomalies")

    # A graph whose dense matrices cannot fit is refused before train.py
    # allocates them: it first builds two dense float64 copies of the
    # adjacency in host memory, 64 GB each for Flickr, which on a large host
    # ends in the kernel's OOM killer rather than in an error.
    need = dense_gpu_bytes(n_nodes, config.n_tree)
    have = torch.cuda.get_device_properties(0).total_memory
    if need > have:
        raise torch.cuda.OutOfMemoryError(
            f"TAM holds at least {2 + config.n_tree} dense {n_nodes} x {n_nodes} float32 matrices "
            f"on the GPU at once, {need / 2**30:.1f} GiB, and this GPU has {have / 2**30:.1f} GiB; "
            "refused before train.py allocates them")

    for name in WRITTEN:                            # never another run's files
        (UPSTREAM / name).unlink(missing_ok=True)
    write_mat(data, UPSTREAM / "data" / f"{STAGED}.mat")

    command = [sys.executable, "train.py", "--dataset", STAGED,
               "--cutting", str(config.cutting), "--N_tree", str(config.n_tree),
               "--lamda", str(config.lamda), "--embedding_dim", str(config.embedding_dim),
               "--weight_decay", repr(config.weight_decay), "--seed", str(config.seed)]
    info(f"[INFO] TAM: {' '.join(command[1:])}")
    result = subprocess.run(command, cwd=str(UPSTREAM))
    if result.returncode != 0:
        raise RuntimeError(f"TAM's train.py exited {result.returncode}; its output is above")

    for name in WRITTEN:
        if not (UPSTREAM / name).is_file():
            raise FileNotFoundError(f"{UPSTREAM / name} is missing: train.py exited 0 without "
                                    "saving what patches/expose-scores.patch makes it save")
    scores = np.load(UPSTREAM / "graflag_scores.npy").astype(float).ravel()
    upstream_auc = float((UPSTREAM / "graflag_auc.txt").read_text())
    if scores.shape[0] != n_nodes:
        raise ValueError(f"TAM returned {scores.shape[0]} scores for {n_nodes} nodes; "
                         "publishing them would misalign every score with its label.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are not finite")

    writer = ResultWriter()          # defaults to $EXP
    writer.save_scores(result_type="NODE_ANOMALY_SCORES",
                       scores=scores.tolist(), ground_truth=truth.tolist())
    writer.add_metadata(method_name="tam", summary={
        "dataset_info": {
            "dataset": p.data.name,
            # Unsupervised and transductive: every node is scored, and the
            # labels are read only for the AUC below.
            "scored_split": "all_nodes",
            "scored_samples": int(scores.shape[0]),
            "anomalies": int(truth.sum()),
        },
        "training_info": {
            "cutting": config.cutting, "n_tree": config.n_tree, "lamda": config.lamda,
            "embedding_dim": config.embedding_dim, "weight_decay": config.weight_decay,
            "seed": config.seed, "lr": 1e-5, "num_epoch": 500,
            # The AUC upstream printed after the last truncation, over exactly
            # the published scores; graflag verify checks the two agree.
            "auc_roc": upstream_auc,
        },
    })
    writer.finalize()
    info(f"[OK] Published {scores.shape[0]} node scores ({int(truth.sum())} anomalies) "
         f"from TAM; upstream's AUC {upstream_auc:.4f}")


if __name__ == "__main__":
    main()
