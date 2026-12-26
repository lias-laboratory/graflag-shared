"""GADAM (ICLR 2024) under GraFlag: upstream's run.py, scoring every node.

GADAM first trains a local model without message passing: an MLP embeds each
node, and a discriminator learns to tell a node's embedding from its own
neighbours' mean (positive) and from another node's (negative). The
positive-pair score measures local consistency. The least consistent 5% of
nodes become pseudo-anomalies and the most consistent 30% pseudo-normals. A
global model then passes messages adaptively, weighted by that consistency,
and scores each node by its similarity to the pseudo-normal centre. The
published score is upstream's, -(global score + local consistency), at the
last global epoch. Nothing reads the labels except the AUC upstream prints.

Upstream reads ``./data/<name>.bin``, a DGL graph with ``feat`` and ``label``.
The bond_* graph is converted with upstream's own ``pyg_to_dgl`` (utils.py),
which the authors' shipped copies of Reddit and Disney match edge for edge.
run.py then runs unmodified apart from ``patches/expose-scores.patch``, which
saves the last epoch's score vector and the AUC upstream printed for it.
"""

import subprocess
import sys
from dataclasses import dataclass

from graflag_runner import (ResultWriter, info, load_attributed_graph, params, paths,
                            seed_all, upstream)

UPSTREAM = upstream("src")          # on sys.path: utils.pyg_to_dgl below is upstream's
STAGED = "graflag"                  # upstream reads ./data/<name>.bin
# What upstream writes into its working directory: its two checkpoints and
# the local model's memo, then the patch's two files.
WRITTEN = ("best_local_model.pkl", "best_global_model.pkl", "memo.pth", "scores.npy", "auc.npy")


@dataclass
class Config:
    local_lr: float = 0.001
    global_lr: float = 0.0005
    local_epochs: int = 100
    global_epochs: int = 50
    out_dim: int = 64
    weight_decay: float = 0.0
    gpu: int = 0
    seed: int = 717


def validate(config):
    for name in ("local_lr", "global_lr"):
        if not getattr(config, name) > 0:
            raise ValueError(f"_{name.upper()} must be > 0, got {getattr(config, name)}")
    for name in ("local_epochs", "global_epochs", "out_dim"):
        if getattr(config, name) < 1:
            raise ValueError(f"_{name.upper()} must be >= 1, got {getattr(config, name)}")
    if config.weight_decay < 0:
        raise ValueError(f"_WEIGHT_DECAY must be >= 0, got {config.weight_decay}")
    if config.gpu < -1:
        raise ValueError(f"_GPU must be a GPU index or -1 for the CPU, got {config.gpu}")
    if config.seed < 0:
        raise ValueError(f"_SEED must be >= 0, got {config.seed}")


def main():
    import dgl
    import numpy as np
    import torch
    from utils import pyg_to_dgl     # upstream's converter

    config = Config(**params(Config))
    validate(config)
    seed_all(config.seed)
    if config.gpu >= 0 and not torch.cuda.is_available():
        raise RuntimeError(f"_GPU={config.gpu} but torch.cuda.is_available() is False; "
                           "pass --no-gpu (or --params GPU=-1) to run on the CPU.")

    p = paths()
    data = load_attributed_graph(p.data)
    truth = (data.y.cpu().numpy().ravel() > 0).astype(int)
    n_nodes = int(data.num_nodes)
    if truth.shape[0] != n_nodes:
        raise ValueError(f"{truth.shape[0]} labels for {n_nodes} nodes")
    info(f"[INFO] {p.data.name}: {n_nodes} nodes, {int(data.edge_index.shape[1])} edges, "
         f"{int(data.x.shape[1])} features, {int(truth.sum())} anomalies")

    # Upstream reads the label only for the AUC it prints, and sklearn's
    # roc_auc_score refuses anything but two classes; a graph whose y codes
    # the anomaly type is given the same 0/1 truth GraFlag scores against.
    data.y = torch.as_tensor(truth)
    graph = pyg_to_dgl(data)
    (UPSTREAM / "data").mkdir(exist_ok=True)
    for name in WRITTEN:                            # never another run's files
        (UPSTREAM / name).unlink(missing_ok=True)
    dgl.save_graphs(str(UPSTREAM / "data" / f"{STAGED}.bin"), [graph])

    command = [sys.executable, "run.py", "--data", STAGED, "--gpu", str(config.gpu),
               "--seed", str(config.seed),
               "--local-lr", repr(config.local_lr), "--global-lr", repr(config.global_lr),
               "--local-epochs", str(config.local_epochs),
               "--global-epochs", str(config.global_epochs),
               "--out-dim", str(config.out_dim), "--weight-decay", repr(config.weight_decay)]
    info(f"[INFO] GADAM: {' '.join(command[1:])}")
    result = subprocess.run(command, cwd=str(UPSTREAM))
    if result.returncode != 0:
        raise RuntimeError(f"GADAM's run.py exited {result.returncode}; its output is above")

    for required in (UPSTREAM / "scores.npy", UPSTREAM / "auc.npy"):
        if not required.is_file():
            raise FileNotFoundError(f"{required} is missing: run.py exited 0 without saving "
                                    "what patches/expose-scores.patch makes it save")
    scores = np.load(UPSTREAM / "scores.npy").astype(float).ravel()
    upstream_auc = float(np.load(UPSTREAM / "auc.npy").ravel()[0])
    if scores.shape[0] != n_nodes:
        raise ValueError(f"GADAM returned {scores.shape[0]} scores for {n_nodes} nodes; "
                         "publishing them would misalign every score with its label.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are not finite")

    writer = ResultWriter()          # defaults to $EXP
    writer.save_scores(result_type="NODE_ANOMALY_SCORES",
                       scores=scores.tolist(), ground_truth=truth.tolist())
    writer.add_metadata(method_name="gadam", summary={
        "dataset_info": {
            "dataset": p.data.name,
            # Unsupervised and transductive: every node is scored, and the
            # labels are read only for the AUC below.
            "scored_split": "all_nodes",
            "scored_samples": int(scores.shape[0]),
            "anomalies": int(truth.sum()),
        },
        "training_info": {
            "local_lr": config.local_lr, "global_lr": config.global_lr,
            "local_epochs": config.local_epochs, "global_epochs": config.global_epochs,
            "out_dim": config.out_dim, "weight_decay": config.weight_decay,
            "gpu": config.gpu, "seed": config.seed,
            # The AUC upstream printed for the last epoch, over exactly the
            # published scores; graflag verify checks the two agree.
            "auc_roc": upstream_auc,
        },
    })
    writer.finalize()
    info(f"[OK] Published {scores.shape[0]} node scores ({int(truth.sum())} anomalies) "
         f"from GADAM; upstream's AUC {upstream_auc:.4f}")


if __name__ == "__main__":
    main()
