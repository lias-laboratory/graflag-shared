"""DyGLib's continuous-time models as unsupervised edge anomaly detectors.

One script for the eight dyglib_* methods, all run from images/dyglib. The
model is chosen from METHOD_NAME, as graflag_bond chooses a PyGOD detector, so
the image holds nothing method-specific.

What runs is DyGLib's own code (the clone at SOURCE_REF): its models, neighbour
sampler, negative sampler, early stopping and link-prediction evaluation. This
script replaces only upstream's train_link_prediction.py, whose data loading
reads DyGLib's own processed files and whose split removes 10% of nodes for an
inductive test this benchmark has no use for. The training step below is that
script's, with the per-model branches folded into embed().

The protocol, fixed before any run (images/dyglib/README.md):

* Input: the snapshot track (datasets/SNAPSHOT_TRACK.md), read through
  graflag_runner.load_track, in either regime: injected (unordered pairs,
  each once) or organic (every interaction of a user with an item, pairs
  repeating, as DyGLib's own datasets are). It carries no features, so every
  node and edge feature is zero, padded to DyGLib's width of 172.
* Training: link prediction with one random negative per edge, as upstream,
  on the training snapshots only. Their last VAL_RATIO by time is held out for
  upstream's early stopping on link-prediction AP and AUC. No anomaly label
  is read before the scores are written.
* Scoring: every test edge, once, in stream order, with the history before it
  (strictly earlier timestamps, DyGLib's sampler rule). Its anomaly score is
  minus the link predictor's logit: an edge the model finds unlikely scores
  high. Memory models (JODIE, DyRep, TGN) first replay the training edges with
  the best parameters, so their memory at the first test edge is the one
  training ended with.
* TIME_BUDGET_S (0: none) stops training before an epoch that would not fit,
  measured by the slowest epoch so far, and scores with the best checkpoint.
"""
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from graflag_runner import (
    ResultWriter, device, info, is_track, load_track, params, paths, seed_all, upstream,
)

STARTED = time.monotonic()

# The DyGLib clone. Its packages are called `models` and `utils` and have no
# __init__.py, so an installed package of either name would win the import
# over them; check_upstream() refuses that instead of running someone else's
# `utils`.
SRC = upstream("src")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import models.MemoryModel  # noqa: E402
import utils.utils  # noqa: E402
from evaluate_models_utils import evaluate_model_link_prediction  # noqa: E402
from models.CAWN import CAWN  # noqa: E402
from models.DyGFormer import DyGFormer  # noqa: E402
from models.GraphMixer import GraphMixer  # noqa: E402
from models.MemoryModel import MemoryModel, compute_src_dst_node_time_shifts  # noqa: E402
from models.modules import MergeLayer  # noqa: E402
from models.TCL import TCL  # noqa: E402
from models.TGAT import TGAT  # noqa: E402
from utils.DataLoader import Data, get_idx_data_loader  # noqa: E402
from utils.EarlyStopping import EarlyStopping  # noqa: E402
from utils.utils import NegativeEdgeSampler, create_optimizer, get_neighbor_sampler  # noqa: E402

MODELS = {
    "dyglib_jodie": "JODIE", "dyglib_dyrep": "DyRep", "dyglib_tgat": "TGAT", "dyglib_tgn": "TGN",
    "dyglib_cawn": "CAWN", "dyglib_tcl": "TCL", "dyglib_graphmixer": "GraphMixer",
    "dyglib_dygformer": "DyGFormer",
}
MEMORY = ("JODIE", "DyRep", "TGN")
# The models upstream hands a neighbour sampler (JODIE reads none).
SAMPLED = ("DyRep", "TGAT", "TGN", "CAWN", "TCL", "GraphMixer", "DyGFormer")
FEAT_DIM = 172  # DyGLib pads node and edge features to this width (utils/DataLoader.py)


@dataclass
class Config:
    """DyGLib's arguments (utils/load_configs.py); each method's .env sets
    the ones its model reads, at upstream's defaults for a dataset its
    best-config table does not name."""
    seed: int = 0
    gpu: int = 0
    batch_size: int = 200
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    optimizer: str = "Adam"
    num_epochs: int = 100
    patience: int = 20
    val_ratio: float = 0.15
    num_neighbors: int = 20
    sample_neighbor_strategy: str = "recent"
    time_scaling_factor: float = 1e-6
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = 0.1
    time_feat_dim: int = 100
    position_feat_dim: int = 172
    walk_length: int = 1
    num_walk_heads: int = 8
    time_gap: int = 2000
    channel_embedding_dim: int = 50
    patch_size: int = 1
    max_input_sequence_length: int = 32
    time_budget_s: float = 0.0


def check_upstream():
    for module in (utils.utils, models.MemoryModel):
        where = Path(module.__file__).resolve()
        if SRC not in where.parents:
            raise ImportError(f"{module.__name__} was imported from {where}, not from the DyGLib "
                              f"clone at {SRC}: another installed package has the same name")


def model_name(method):
    if method not in MODELS:
        raise ValueError(f"METHOD_NAME={method!r} is not one of the DyGLib methods: {sorted(MODELS)}")
    return MODELS[method]


def split(track, val_ratio):
    """The track as DyGLib Data: (all edges, fit, validation, test).

    Node ids move up by one because DyGLib keeps 0 for padding; edge ids are
    1..E in stream order for the same reason. Labels are zero throughout: the
    real ones are kept apart and reach only the published result.
    """
    # Seconds, as DyGLib's own copies have them: the organic Reddit track keeps
    # its milliseconds as integers (track.json time_unit_s 0.001).
    t = track["time"].astype(np.float64) * float(track["info"].get("time_unit_s", 1))
    if (np.diff(t) < 0).any():
        raise ValueError("the track's timestamps go backwards; DyGLib's neighbour sampler "
                         "searches each node's history by time and needs them sorted")
    if not 0 < val_ratio < 1:
        raise ValueError(f"VAL_RATIO={val_ratio}: it must be strictly between 0 and 1")
    src, dst = track["src"] + 1, track["dst"] + 1
    edge_ids = np.arange(1, len(t) + 1)
    train = track["train"]
    val_time = float(np.quantile(t[train], 1 - val_ratio))
    fit, val, test = train & (t <= val_time), train & (t > val_time), ~train
    for name, mask in (("fit", fit), ("validation", val), ("test", test)):
        if not mask.any():
            raise ValueError(f"the {name} part is empty (VAL_RATIO={val_ratio}, "
                             f"{int(train.sum())} training edges)")
    zeros = np.zeros(len(t), dtype=np.int64)

    def part(mask):
        return Data(src_node_ids=src[mask], dst_node_ids=dst[mask], node_interact_times=t[mask],
                    edge_ids=edge_ids[mask], labels=zeros[mask])

    return part(np.ones(len(t), dtype=bool)), part(fit), part(val), part(test), (fit, val, test)


def undirected_sampler(*parts, seed=None):
    """Random negatives over every node of `parts`, either end.

    The injected regime's pairs are unordered (src < dst), and upstream samples
    a negative destination from the destination column alone, which here
    would never draw the lowest-numbered nodes.
    """
    ends = np.concatenate([ids for d in parts for ids in (d.src_node_ids, d.dst_node_ids)])
    return NegativeEdgeSampler(src_node_ids=ends, dst_node_ids=ends, seed=seed)


def negative_sampler(track, *parts, seed=None):
    """The negative sampler for the track's regime.

    Organic: src is a user and dst an item (build_organic_track.py), so a
    negative is the positive's user with a random item, upstream's own rule
    for its bipartite datasets; drawing from either end would mostly pair a
    user with a user, which no row can be. Injected: undirected_sampler().
    """
    if track["info"].get("regime", "injected") == "organic":
        return NegativeEdgeSampler(src_node_ids=np.concatenate([d.src_node_ids for d in parts]),
                                   dst_node_ids=np.concatenate([d.dst_node_ids for d in parts]), seed=seed)
    return undirected_sampler(*parts, seed=seed)


def build_model(name, cfg, node_feats, edge_feats, sampler, fit, dev):
    common = dict(node_raw_features=node_feats, edge_raw_features=edge_feats, neighbor_sampler=sampler,
                  time_feat_dim=cfg.time_feat_dim, dropout=cfg.dropout, device=dev)
    if name == "TGAT":
        backbone = TGAT(num_layers=cfg.num_layers, num_heads=cfg.num_heads, **common)
    elif name in MEMORY:
        shifts = compute_src_dst_node_time_shifts(fit.src_node_ids, fit.dst_node_ids, fit.node_interact_times)
        backbone = MemoryModel(model_name=name, num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                               src_node_mean_time_shift=shifts[0], src_node_std_time_shift=shifts[1],
                               dst_node_mean_time_shift_dst=shifts[2], dst_node_std_time_shift=shifts[3],
                               **common)
    elif name == "CAWN":
        backbone = CAWN(position_feat_dim=cfg.position_feat_dim, walk_length=cfg.walk_length,
                        num_walk_heads=cfg.num_walk_heads, **common)
    elif name == "TCL":
        backbone = TCL(num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                       num_depths=cfg.num_neighbors + 1, **common)
    elif name == "GraphMixer":
        backbone = GraphMixer(num_tokens=cfg.num_neighbors, num_layers=cfg.num_layers, **common)
    elif name == "DyGFormer":
        if cfg.max_input_sequence_length % cfg.patch_size:
            raise ValueError(f"MAX_INPUT_SEQUENCE_LENGTH={cfg.max_input_sequence_length} is not a "
                             f"multiple of PATCH_SIZE={cfg.patch_size}")
        backbone = DyGFormer(channel_embedding_dim=cfg.channel_embedding_dim, patch_size=cfg.patch_size,
                             num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                             max_input_sequence_length=cfg.max_input_sequence_length, **common)
    else:
        raise ValueError(f"no constructor for {name}")
    predictor = MergeLayer(input_dim1=FEAT_DIM, input_dim2=FEAT_DIM, hidden_dim=FEAT_DIM, output_dim=1)
    return nn.Sequential(backbone, predictor).to(dev)


def embed(model, name, cfg, src, dst, times, edge_ids=None, positive=True):
    """Upstream's per-model call of compute_src_dst_node_temporal_embeddings."""
    backbone = model[0]
    if name in ("TGAT", "CAWN", "TCL"):
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times, num_neighbors=cfg.num_neighbors)
    if name in MEMORY:
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
            edge_ids=edge_ids if positive else None, edges_are_positive=positive,
            num_neighbors=cfg.num_neighbors)
    if name == "GraphMixer":
        return backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src, dst_node_ids=dst, node_interact_times=times,
            num_neighbors=cfg.num_neighbors, time_gap=cfg.time_gap)
    return backbone.compute_src_dst_node_temporal_embeddings(
        src_node_ids=src, dst_node_ids=dst, node_interact_times=times)


def batches(data, size):
    for idx in get_idx_data_loader(indices_list=list(range(len(data.src_node_ids))),
                                   batch_size=size, shuffle=False):
        idx = idx.numpy()
        yield (data.src_node_ids[idx], data.dst_node_ids[idx],
               data.node_interact_times[idx], data.edge_ids[idx])


def train_epoch(model, name, cfg, fit, sampler, negatives, optimizer, loss_func):
    """One pass over the fit edges: upstream's training step."""
    model.train()
    if name in SAMPLED:
        model[0].set_neighbor_sampler(sampler)
    if name in MEMORY:
        model[0].memory_bank.__init_memory_bank__()
    losses = []
    for src, dst, times, edge_ids in batches(fit, cfg.batch_size):
        _, neg_dst = negatives.sample(size=len(src))
        if name in MEMORY:  # negatives first: they must not update the memory
            neg = embed(model, name, cfg, src, neg_dst, times, positive=False)
            pos = embed(model, name, cfg, src, dst, times, edge_ids, positive=True)
        else:
            pos = embed(model, name, cfg, src, dst, times)
            neg = embed(model, name, cfg, src, neg_dst, times)
        p_pos = model[1](input_1=pos[0], input_2=pos[1]).squeeze(dim=-1).sigmoid()
        p_neg = model[1](input_1=neg[0], input_2=neg[1]).squeeze(dim=-1).sigmoid()
        predicts = torch.cat([p_pos, p_neg], dim=0)
        labels = torch.cat([torch.ones_like(p_pos), torch.zeros_like(p_neg)], dim=0)
        loss = loss_func(input=predicts, target=labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if name in MEMORY:
            model[0].memory_bank.detach_memory_bank()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def score_test(model, name, cfg, history, test, sampler):
    """Minus the link predictor's logit for every test edge, in stream order."""
    model.eval()
    if name in SAMPLED:
        model[0].set_neighbor_sampler(sampler)
    if name in MEMORY:
        model[0].memory_bank.__init_memory_bank__()
        for src, dst, times, edge_ids in batches(history, cfg.batch_size):
            embed(model, name, cfg, src, dst, times, edge_ids, positive=True)
    out = []
    for src, dst, times, edge_ids in batches(test, cfg.batch_size):
        pos = embed(model, name, cfg, src, dst, times, edge_ids, positive=True)
        out.append(-model[1](input_1=pos[0], input_2=pos[1]).squeeze(dim=-1).double().cpu().numpy())
    scores = np.concatenate(out)
    if len(scores) != len(test.src_node_ids):
        raise RuntimeError(f"{len(scores)} scores for {len(test.src_node_ids)} test edges")
    if not np.isfinite(scores).all():
        raise RuntimeError(f"{int((~np.isfinite(scores)).sum())} test scores are not finite")
    return scores


def main():
    check_upstream()
    run = paths()
    name = model_name(os.environ.get("METHOD_NAME", ""))
    cfg = Config(**params(Config))
    seed_all(cfg.seed)
    if not is_track(run.data):
        raise ValueError(f"{run.data} is not a snapshot-track dataset (snap_*); the DyGLib "
                         f"methods read only the track")
    track = load_track(run.data, repeated_pairs=True)  # DyGLib's own datasets repeat pairs
    full, fit, val, test, (fit_mask, val_mask, test_mask) = split(track, cfg.val_ratio)
    info(f"[INFO] DyGLib {name} on {run.dataset}: {len(fit.src_node_ids)} fit, "
         f"{len(val.src_node_ids)} validation, {len(test.src_node_ids)} test edges")

    dev = device(cfg.gpu)
    node_feats = np.zeros((int(track["info"]["nodes"]) + 1, FEAT_DIM))
    edge_feats = np.zeros((len(full.src_node_ids) + 1, FEAT_DIM))
    # Upstream's seeds for its samplers: 0 for training, 1 for evaluation.
    fit_sampler = get_neighbor_sampler(data=fit, sample_neighbor_strategy=cfg.sample_neighbor_strategy,
                                       time_scaling_factor=cfg.time_scaling_factor, seed=0)
    full_sampler = get_neighbor_sampler(data=full, sample_neighbor_strategy=cfg.sample_neighbor_strategy,
                                        time_scaling_factor=cfg.time_scaling_factor, seed=1)
    fit_negatives = negative_sampler(track, fit)
    val_negatives = negative_sampler(track, fit, val, seed=0)  # nothing from the test period
    val_loader = get_idx_data_loader(indices_list=list(range(len(val.src_node_ids))),
                                     batch_size=cfg.batch_size, shuffle=False)

    model = build_model(name, cfg, node_feats, edge_feats, fit_sampler, fit, str(dev))
    optimizer = create_optimizer(model=model, optimizer_name=cfg.optimizer,
                                 learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_func = nn.BCELoss()
    logger = logging.getLogger("dyglib")
    writer = ResultWriter()

    with tempfile.TemporaryDirectory() as checkpoints:
        stopping = EarlyStopping(patience=cfg.patience, save_model_folder=checkpoints,
                                 save_model_name=name, logger=logger, model_name=name)
        epoch_s, best, stopped_by = [], None, "epochs"
        for epoch in range(1, cfg.num_epochs + 1):
            if cfg.time_budget_s > 0 and epoch_s and \
                    time.monotonic() - STARTED + max(epoch_s) > cfg.time_budget_s:
                stopped_by = "time_budget"
                info(f"[INFO] Epoch {epoch} would not fit in TIME_BUDGET_S={cfg.time_budget_s:g} "
                     f"(slowest epoch {max(epoch_s):.0f} s); stopping")
                break
            began = time.monotonic()
            loss = train_epoch(model, name, cfg, fit, fit_sampler, fit_negatives, optimizer, loss_func)
            _, metrics = evaluate_model_link_prediction(
                model_name=name, model=model, neighbor_sampler=full_sampler,
                evaluate_idx_data_loader=val_loader, evaluate_neg_edge_sampler=val_negatives,
                evaluate_data=val, loss_func=loss_func, num_neighbors=cfg.num_neighbors,
                time_gap=cfg.time_gap)
            val_ap = float(np.mean([m["average_precision"] for m in metrics]))
            val_auc = float(np.mean([m["roc_auc"] for m in metrics]))
            epoch_s.append(time.monotonic() - began)
            writer.spot("training", epoch=epoch, loss=loss, val_ap=val_ap, val_roc_auc=val_auc,
                        seconds=round(epoch_s[-1], 1))
            info(f"[INFO] Epoch {epoch}: loss {loss:.4f}, validation link AP {val_ap:.4f}, "
                 f"AUC {val_auc:.4f} ({epoch_s[-1]:.0f} s)")
            stop = stopping.step([("average_precision", val_ap, True), ("roc_auc", val_auc, True)], model)
            if stopping.counter == 0:
                best = {"epoch": epoch, "val_link_ap": val_ap, "val_link_roc_auc": val_auc}
            if stop:
                stopped_by = "early_stopping"
                break
        if best is None:
            raise RuntimeError("no epoch completed, so there is no checkpoint to score with")
        # The best epoch's parameters. Upstream's load_checkpoint() also
        # unpickles a memory model's last raw messages, which torch >= 2.6
        # refuses by default; scoring replays the history instead, so only
        # the parameters are needed.
        model.load_state_dict(torch.load(stopping.save_model_path, map_location=dev, weights_only=True))

    history = Data(src_node_ids=full.src_node_ids[~test_mask], dst_node_ids=full.dst_node_ids[~test_mask],
                   node_interact_times=full.node_interact_times[~test_mask],
                   edge_ids=full.edge_ids[~test_mask], labels=full.labels[~test_mask])
    scores = score_test(model, name, cfg, history, test, full_sampler)
    labels = track["label"][test_mask].astype(int)
    # The method's own AUC over exactly the published scores, for graflag
    # verify to compare against the evaluator's. Nothing above reads labels.
    test_auc = float(roc_auc_score(labels, scores))

    writer.save_scores(
        result_type="EDGE_STREAM_ANOMALY_SCORES",
        scores=scores.tolist(),
        edges=np.stack([track["src"][test_mask], track["dst"][test_mask]], axis=1).tolist(),
        timestamps=track["time"][test_mask].tolist(),
        ground_truth=labels.tolist(),
    )
    writer.add_metadata(
        exp_name=run.experiment,
        method_name=f"DyGLib {name}",
        dataset=run.dataset,
        method_parameters=asdict(cfg),
        summary={
            "test_auc": test_auc,
            "model": name,
            "score": "minus the link predictor's logit",
            "epochs_completed": len(epoch_s),
            "stopped_by": stopped_by,
            "best": best,
            "dataset_info": {
                "scored_split": "test",
                "scored_samples": int(test_mask.sum()),
                "fit_edges": int(fit_mask.sum()),
                "validation_edges": int(val_mask.sum()),
                "input": "snapshot track",
                "track": {k: track["info"][k] for k in ("graph", "rate", "data_seed", "edges_sha256")},
            },
        },
    )
    info(f"[OK] {len(scores)} test edges scored (own AUC {test_auc:.4f}); "
         f"results written to {writer.finalize()}")


if __name__ == "__main__":
    main()
