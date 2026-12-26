"""PREM (ICDM 2023) under GraFlag: upstream's run.py, scoring every node.

PREM precomputes, once, each node's k-hop neighbourhood aggregate minus its
own weighted features, then trains a linear discriminator to tell a node's
features from its own aggregate (label 0) and from a shuffled node's (label
1). A node's anomaly score is the negative cosine similarity between its two
projections. Training keeps the checkpoint with the lowest loss on the
matching pairs; nothing reads the labels except the AUC upstream prints.

Upstream reads ``./dataset/<name>.mat`` from its working directory. The
bond_* graph is rendered there with ``graflag_runner.write_mat``
(``Network``, ``Attributes``, ``Label``), plus the ``Class`` field
upstream's loader also reads: it one-hot encodes the node classes and
discards them, and the bond_* graphs carry none, so it is written as one
class. run.py then runs unmodified apart from ``patches/expose-scores.patch``,
which saves the score vector and the AUC it already computed.
"""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass

from graflag_runner import (ResultWriter, info, load_attributed_graph, params, paths,
                            seed_all, upstream, write_mat)

UPSTREAM = upstream("src")          # raises if the clone is missing
STAGED = "graflag"                  # upstream reads ./dataset/<name>.mat
RESULTS = UPSTREAM / "results"      # the patch saves scores.npy and auc.json here


@dataclass
class Config:
    lr: float = 0.0005
    alpha: float = 0.3
    gamma: float = 0.4
    n_hidden: int = 128
    k: int = 2
    num_epoch: int = 1500
    weight_decay: float = 0.0
    seed: int = 1


def validate(config):
    if not config.lr > 0:
        raise ValueError(f"_LR must be > 0, got {config.lr}")
    for name in ("alpha", "gamma", "weight_decay"):
        if getattr(config, name) < 0:
            raise ValueError(f"_{name.upper()} must be >= 0, got {getattr(config, name)}")
    for name in ("n_hidden", "k", "num_epoch"):
        if getattr(config, name) < 1:
            raise ValueError(f"_{name.upper()} must be >= 1, got {getattr(config, name)}")
    if config.seed < 0:
        raise ValueError(f"_SEED must be >= 0, got {config.seed}")


def stage(data, mat_path):
    """Write the graph as upstream's .mat, with the one-class Class field."""
    import numpy as np
    import scipy.io as sio

    write_mat(data, mat_path)
    # spmatrix=False is scipy's coming default; upstream's loader wraps both
    # sparse fields in csr_matrix/lil_matrix, so it reads them identically.
    fields = {k: v for k, v in sio.loadmat(str(mat_path), spmatrix=False).items()
              if not k.startswith("__")}
    fields["Class"] = np.ones((int(data.num_nodes), 1))
    sio.savemat(str(mat_path), fields)


def main():
    import numpy as np
    import torch

    config = Config(**params(Config))
    validate(config)
    seed_all(config.seed)

    # run_experiment() calls torch.cuda.reset_peak_memory_stats() whatever
    # device it was given, so without CUDA it fails after preprocessing.
    if not torch.cuda.is_available():
        raise RuntimeError("PREM requires CUDA: its run_experiment() calls "
                           "torch.cuda.reset_peak_memory_stats() unconditionally, and "
                           "torch.cuda.is_available() is False. Run it with a GPU.")

    p = paths()
    data = load_attributed_graph(p.data)
    truth = (data.y.cpu().numpy().ravel() > 0).astype(int)
    n_nodes = int(data.num_nodes)
    if truth.shape[0] != n_nodes:
        raise ValueError(f"{truth.shape[0]} labels for {n_nodes} nodes")
    info(f"[INFO] {p.data.name}: {n_nodes} nodes, {int(data.edge_index.shape[1])} edges, "
         f"{int(data.x.shape[1])} features, {int(truth.sum())} anomalies")

    # Upstream caches the precomputed aggregates under ./cache/<name>.pickle
    # and reloads them when present; a stale one would be another graph's.
    for stale in (UPSTREAM / "cache", UPSTREAM / "ckpt", RESULTS):
        shutil.rmtree(stale, ignore_errors=True)
    stage(data, UPSTREAM / "dataset" / f"{STAGED}.mat")

    command = [sys.executable, "run.py", "--dataset", STAGED,
               "--lr", repr(config.lr), "--alpha", repr(config.alpha),
               "--gamma", repr(config.gamma), "--n_hidden", str(config.n_hidden),
               "--k", str(config.k), "--num_epoch", str(config.num_epoch),
               "--weight_decay", repr(config.weight_decay), "--seed", str(config.seed),
               "--device", "cuda:0", "--resultdir", str(RESULTS)]
    info(f"[INFO] PREM: {' '.join(command[1:])}")
    result = subprocess.run(command, cwd=str(UPSTREAM))
    if result.returncode != 0:
        raise RuntimeError(f"PREM's run.py exited {result.returncode}; its output is above")

    for required in (RESULTS / "scores.npy", RESULTS / "auc.json"):
        if not required.is_file():
            raise FileNotFoundError(f"{required} is missing: run.py exited 0 without saving "
                                    "what patches/expose-scores.patch makes it save")
    scores = np.load(RESULTS / "scores.npy").astype(float).ravel()
    upstream_auc = float(json.loads((RESULTS / "auc.json").read_text())["auc"])
    if scores.shape[0] != n_nodes:
        raise ValueError(f"PREM returned {scores.shape[0]} scores for {n_nodes} nodes; "
                         "publishing them would misalign every score with its label.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are not finite")

    writer = ResultWriter()          # defaults to $EXP
    writer.save_scores(result_type="NODE_ANOMALY_SCORES",
                       scores=scores.tolist(), ground_truth=truth.tolist())
    writer.add_metadata(method_name="prem", summary={
        "dataset_info": {
            "dataset": p.data.name,
            # Unsupervised and transductive: every node is scored, and the
            # labels are read only for the AUC below.
            "scored_split": "all_nodes",
            "scored_samples": int(scores.shape[0]),
            "anomalies": int(truth.sum()),
        },
        "training_info": {
            "lr": config.lr, "alpha": config.alpha, "gamma": config.gamma,
            "n_hidden": config.n_hidden, "k": config.k, "num_epoch": config.num_epoch,
            "weight_decay": config.weight_decay, "seed": config.seed,
            # The AUC upstream measured over exactly the published scores,
            # against the same labels; graflag verify checks the two agree.
            "auc_roc": upstream_auc,
        },
    })
    writer.finalize()
    info(f"[OK] Published {scores.shape[0]} node scores ({int(truth.sum())} anomalies) "
         f"from PREM; upstream's AUC {upstream_auc:.4f}")


if __name__ == "__main__":
    main()
