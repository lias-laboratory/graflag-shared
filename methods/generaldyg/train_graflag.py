"""
GraFlag-integrated training script for GeneralDyG.

Trains upstream's model on the training split and publishes its scores for
the test split; `_SELECT` decides which epoch's (epoch_rule.py).
"""

import gc
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data
from sklearn.metrics import roc_auc_score

from graflag_runner import (
    ResultWriter, apply_params, device, info, is_track, load_track, paths,
    seed_all, upstream,
)
from epoch_rule import SELECTIONS, EpochRule, TimeBudget
from track_input import write_track_csv

# The run's clock for _TIME_BUDGET_S: the pickle build and data loading count.
STARTED = time.monotonic()

# The GeneralDyG clone, and the only place this script says where it is.
# upstream() anchors on this file's directory and raises if the checkout is
# missing, instead of failing later with an unexplained ImportError.
UPSTREAM = upstream("src")

import datasets as dataset                                  # noqa: E402
from model.CensNet import CensNet                           # noqa: E402
from model.Combine import CombinedModel                     # noqa: E402
from model.Transformer import TransformerBinaryClassifier   # noqa: E402
from option import args                                     # noqa: E402
from utils import EarlyStopMonitor                          # noqa: E402


def set_seed(seed):
    """Seed everything, then ask torch for bit-reproducible kernels.

    seed_all() covers random/numpy/torch and PYTHONHASHSEED for every method;
    what follows is specific to GeneralDyG, which trades throughput for exact
    reproducibility.
    """
    seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def criterion(logits, labels):
    loss_classify = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss_classify = torch.mean(loss_classify)
    return loss_classify


def eval_epoch(data_loader, model, dev):
    """Evaluate and return predictions and labels."""
    m_loss, m_pred, m_label = np.array([]), np.array([]), np.array([])
    with torch.no_grad():
        model.eval()
        for batch_sample in data_loader:
            input_nodes_feature = batch_sample["input_nodes_feature"]
            input_edges_feature = batch_sample["input_edges_feature"]
            input_edges_pad = batch_sample["input_edges_pad"]
            labels = batch_sample["labels"]
            Tmats = batch_sample["Tmats"]
            adjs = batch_sample["adjs"]
            eadjs = batch_sample["eadjs"]
            mask_edge = batch_sample["mask_edge"]

            input_nodes_feature = [tensor.to(dev) for tensor in input_nodes_feature]
            input_edges_feature = [tensor.to(dev) for tensor in input_edges_feature]
            Tmats = [tensor.to(dev) for tensor in Tmats]
            adjs = [tensor.to(dev) for tensor in adjs]
            eadjs = [tensor.to(dev) for tensor in eadjs]

            logits = model(
                input_nodes_feature,
                input_edges_feature,
                input_edges_pad.to(dev),
                eadjs,
                adjs,
                Tmats,
                mask_edge.to(dev),
            )
            y = labels.to(dev)
            y = y.to(torch.float32)

            c_loss = np.array([criterion(logits, y).cpu()])
            pred_score = logits.cpu().numpy().flatten()
            y = y.cpu().numpy().flatten()
            m_loss = np.concatenate((m_loss, c_loss))
            m_pred = np.concatenate((m_pred, pred_score))
            m_label = np.concatenate((m_label, y))

        auc_roc = roc_auc_score(m_label, m_pred) if len(np.unique(m_label)) > 1 else 0.0
    return np.mean(m_loss), auc_roc, m_pred, m_label


# Runs upstream's generate_datasets.py unchanged, with `random` seeded first.
# The generator draws from the stdlib `random` (node masking, edge weights)
# and never seeds it, so two builds of the same CSV differed.
_SEEDED_GENERATOR = (
    "import random, runpy, sys\n"
    "seed, script = int(sys.argv[1]), sys.argv[2]\n"
    "random.seed(seed)\n"
    "sys.path.insert(0, script.rsplit('/', 1)[0])\n"
    "sys.argv = [script] + sys.argv[3:]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


BUILD_RECORD = "build.json"   # beside each cached pickle: {"build_s": seconds}


def build_pickle(dir_data, config, cache_root=None, key=""):
    """Return (directory holding `<data_set>.pkl`, seconds spent building it; 0 if reused).

    Upstream's DygDataset reads `{config.dir_data}/{data_set}.pkl`, but
    generate_datasets.py writes `{data_set}.pkl` into the current directory.
    This used to run the generator from /app, so on a three-node GPU cluster
    (2026-11-17) it spent 2 h 26 min building a pickle inside the container,
    exited 0, and the run then failed opening the one in the dataset
    directory -- which was never written, so every run would have built it
    again and failed the same way.

    The pickle is a function of three things, and is cached under all three:
    the CSV (`data_set`, `neg`) and the seed. The generator reads no other
    option (data_set, dir_data and neg are the only `config.` fields in it),
    and its only randomness is the stdlib `random`, seeded here. A cache named
    after `data_set` alone would hand a run with another `NEG` the pickle of
    the first one.

    The generator runs in a scratch directory and the result is moved into
    place with os.replace, so a run killed mid-build, or two building at once,
    cannot leave a truncated pickle that a later run takes for a finished one.
    An exit 0 that leaves no pickle raises.

    The cache sits under `cache_root` (default `dir_data`): on the snapshot
    track the CSV is written to a scratch directory, and the pickle is kept
    beside the track's edges.csv instead, with `key` naming that file's
    sha256 so a rebuilt track cannot be handed an old pickle.

    The build time is returned so the run can record it: a run that reuses a
    pickle spends none, and the benchmark's 4 h budget counts the build for
    every run of the same seed (benchmark/snapshot_track/make_jobs.py). So a
    build also writes it to BUILD_RECORD beside the pickle, before the pickle
    is moved into place, and a run that reuses the pickle reads it back: the
    third value returned is that recorded time (None when the record is
    missing), which a run under _TIME_BUDGET_S charges to its own clock.
    """
    import shutil
    cache = (Path(cache_root) if cache_root is not None else dir_data) / ".generaldyg" / \
        f"{config.data_set}-neg{config.neg}-seed{config.seed}{key}"
    target = cache / f"{config.data_set}.pkl"
    record = cache / BUILD_RECORD
    if target.is_file():
        recorded = json.loads(record.read_text())["build_s"] if record.is_file() else None
        info(f"[INFO] Using {target} (built in "
             + ("an unrecorded time)" if recorded is None else f"{recorded / 60:.1f} min)"))
        return cache, 0.0, recorded
    csv = dir_data / f"{config.data_set}_0.5_0.{config.neg}.csv"
    if not csv.is_file():
        raise FileNotFoundError(f"{csv}: the generator's input for neg={config.neg}")
    cache.mkdir(parents=True, exist_ok=True)
    scratch = cache / f".build-{os.getpid()}"
    scratch.mkdir()
    started = time.monotonic()
    try:
        info(f"[INFO] Building {target} from {csv.name}, generator seeded with "
             f"{config.seed} (upstream's generate_datasets.py, run once)")
        subprocess.run(
            ["python3", "-c", _SEEDED_GENERATOR, str(config.seed),
             str(UPSTREAM / "generate_datasets.py"),
             "--dir_data", str(dir_data),
             "--data_set", config.data_set,
             "--neg", str(config.neg)],
            check=True, cwd=scratch,
            env=dict(os.environ, PYTHONHASHSEED=str(config.seed)),
        )
        built = scratch / f"{config.data_set}.pkl"
        if not built.is_file():
            raise RuntimeError(
                f"generate_datasets.py exited 0 but wrote no {built.name} in {scratch}")
        built_s = time.monotonic() - started
        written = scratch / BUILD_RECORD
        written.write_text(json.dumps({"build_s": built_s, "source": "measured by the builder"}) + "\n")
        os.replace(written, record)   # first: a pickle never sits without its record
        os.replace(built, target)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    info(f"[OK] Built {target} in {built_s / 60:.1f} min")
    return cache, built_s, 0.0


def main():
    run = paths()

    # GeneralDyG configures itself from upstream's own argparse namespace, so
    # unlike the other methods it has no Config of its own: the accepted names
    # and their defaults are upstream's, and the .env lists only what GraFlag
    # overrides. apply_params() writes those onto the namespace directly.
    #
    # It used to go through --pass-env-args instead, which is unsafe here:
    # upstream declares --gpus and no --gpu, so argparse's abbreviation
    # matching turned _GPU=0 into gpus=0.
    config = args
    # GraFlag's own option, so upstream's namespace has no default for it:
    # apply_params() only writes names already there.
    config.select = "test_labels"
    config.time_budget_s = 0.0   # seconds of running time, last_epoch only (epoch_rule.TimeBudget)
    injected = apply_params(config, ignore={"gpu"})   # _GPU is read by device()
    if config.select not in SELECTIONS:   # before the pickle build, not hours after it
        raise ValueError(f"_SELECT must be one of {', '.join(SELECTIONS)}, got {config.select!r}")
    if config.time_budget_s and config.select != "last_epoch":
        # Upstream's rule runs as published; a budget would change when it stops.
        raise ValueError(f"_TIME_BUDGET_S applies to _SELECT=last_epoch only, not {config.select!r}")
    TimeBudget(config.time_budget_s, STARTED)   # refuses a negative budget before the pickle build
    config.dir_data = str(run.data)

    # The dataset directory names itself after the method; upstream's loaders
    # want the bare name.
    dir_data = run.data
    if dir_data.name == "generaldyg_btc_alpha":
        config.data_set = "btc_alpha"
    elif dir_data.name == "generaldyg_btc_otc":
        config.data_set = "btc_otc"

    # On a snapshot-track dataset (snap_btc_alpha_inj10) the track is the
    # input: its graph and rate replace data_set and _NEG, and the CSV the
    # generator reads is written from it (track_input.py says why the formats
    # agree, and refuses a graph or split upstream cannot take).
    track = load_track(run.data) if is_track(run.data) else None
    cache_key = ""
    if track is not None:
        dir_data = Path(tempfile.mkdtemp(prefix="generaldyg-track-"))
        config.data_set, config.neg, csv = write_track_csv(track, dir_data)
        cache_key = "-track-" + track["info"]["edges_sha256"][:12]
        info(f"[INFO] Snapshot track {run.data.name}: wrote {csv.name} "
             f"(data_set={config.data_set}, neg={config.neg})")

    # This used to be a hardcoded "cuda:0", so a service Swarm scheduled
    # without reserving a GPU still took one. device() reads _GPU, where -1
    # means CPU -- but this model cannot run on one, so a CPU device is refused
    # here, before the pickle build (2 h 26 min for btc_alpha the first time)
    # rather than at the first forward pass after it.
    dev = device()
    if dev.type != "cuda":
        raise RuntimeError(
            "GeneralDyG needs a GPU and this run has none (_GPU="
            f"{os.environ.get('_GPU', '')!r}, or no GPU visible). Upstream moves "
            "tensors to 'cuda' unconditionally in every forward pass "
            "(model/layers.py:50-51 and 64-65, model/Combine.py:18), so "
            "`graflag run --no-gpu` cannot work for this method.")

    # upstream's DygDataset reads the pickle from config.dir_data.
    cache, pickle_build_s, pickle_charged_s = build_pickle(dir_data, config, cache_root=run.data, key=cache_key)
    config.dir_data = str(cache)
    if pickle_charged_s is None and config.time_budget_s:
        raise RuntimeError(
            f"{cache}: the reused pickle has no {BUILD_RECORD}, so its build time cannot be "
            f"charged to _TIME_BUDGET_S; record it (pickle_builds.py has it from the builder's log)")
    # A reused pickle's build counts against the budget as if this run had built it.
    budget = TimeBudget(config.time_budget_s, STARTED - (pickle_charged_s or 0.0))

    set_seed(config.seed)

    writer = ResultWriter()

    # Load datasets
    print("Loading datasets...")
    dataset_train = dataset.DygDataset(config, "train")
    dataset_test = dataset.DygDataset(config, "test")

    collate_fn = dataset.Collate(config)

    loader_train = torch.utils.data.DataLoader(
        dataset=dataset_train,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_data_workers,
        # Upstream's train.py pins (pin_memory=True), and this followed it. On
        # two of the three nodes, node-1 and node-2, a host-to-GPU copy
        # from pinned memory delivers corrupted data: the first run there got
        # 896,452 non-finite values in one batch's eadjs, every weight was
        # NaN after the first optimizer step, and the run died in the first
        # evaluation. Pinning changes no value, only transfer speed, so it is
        # off. See README.md and validation/ for the method-free reproduction.
        pin_memory=False,
        collate_fn=collate_fn.dyg_collate_fn,
    )

    loader_test = torch.utils.data.DataLoader(
        dataset=dataset_test,
        batch_size=config.batch_size,
        shuffle=False,  # Don't shuffle for final predictions
        num_workers=config.num_data_workers,
        collate_fn=collate_fn.dyg_collate_fn,
    )

    # Build model
    print("Building model...")
    GNN = CensNet(config.input_dim, config.drop_out)
    transformer = TransformerBinaryClassifier(
        config, dev, hidden_size=config.hidden_dim
    )
    backbone = CombinedModel(GNN, transformer)
    model = backbone.to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    # Training loop
    print(f"Starting training (_SELECT={config.select})...")
    best_model_state = None
    rule = EpochRule(config.select, EarlyStopMonitor(higher_better=True))
    stopped_by = "epochs"

    for epoch in range(config.n_epochs):
        budget.start_epoch()
        # Training
        model.train()
        train_loss = 0.0
        n_batches = 0

        for batch_idx, batch_sample in enumerate(loader_train):
            input_nodes_feature = batch_sample["input_nodes_feature"]
            input_edges_feature = batch_sample["input_edges_feature"]
            input_edges_pad = batch_sample["input_edges_pad"]
            labels = batch_sample["labels"]
            Tmats = batch_sample["Tmats"]
            adjs = batch_sample["adjs"]
            eadjs = batch_sample["eadjs"]
            mask_edge = batch_sample["mask_edge"]

            input_nodes_feature = [tensor.to(dev) for tensor in input_nodes_feature]
            input_edges_feature = [tensor.to(dev) for tensor in input_edges_feature]
            Tmats = [tensor.to(dev) for tensor in Tmats]
            adjs = [tensor.to(dev) for tensor in adjs]
            eadjs = [tensor.to(dev) for tensor in eadjs]

            optimizer.zero_grad()
            logits = model(
                input_nodes_feature,
                input_edges_feature,
                input_edges_pad.to(dev),
                eadjs,
                adjs,
                Tmats,
                mask_edge.to(dev),
            )
            y = labels.to(dev).to(torch.float32)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / n_batches

        # Not validation: loader_test is upstream's test split, and
        # GeneralDyG has no third one. Upstream prints these as `val loss` and
        # `val auc` (train.py:181-192) and this integration followed it, so
        # training.csv carried a val_auc column -- and training_curves.png a
        # legend entry -- for the test AUC under another name.
        test_loss, test_auc, _, _ = eval_epoch(loader_test, model, dev)

        print(
            f"Epoch {epoch+1}/{config.n_epochs} - Train Loss: {avg_train_loss:.4f}, Test Loss: {test_loss:.4f}, Test AUC: {test_auc:.4f}"
        )

        # Track metrics with spot()
        writer.spot(
            "training",
            epoch=epoch + 1,
            train_loss=avg_train_loss,
            test_loss=test_loss,
            test_auc=test_auc,
        )

        # Snapshot the best epoch's weights.
        #
        # .clone() per tensor, not state_dict().copy(): state_dict() hands back
        # the live parameter tensors, and copy() copies the dict around them.
        # The optimizer then updates those same tensors in place, so the
        # "snapshot" tracked training and load_state_dict below restored the
        # weights onto themselves -- a no-op that looked like a checkpoint.
        # The run that exposed it had its best AUC at epoch 1 (0.7806) and
        # published epoch 2's scores (0.6829), the last epoch's, while
        # reporting that the best checkpoint had been loaded.
        #
        # Which epoch is kept, and when training stops, is the rule's
        # (epoch_rule.py): upstream's, on the test AUC, under
        # _SELECT=test_labels; none, under last_epoch, which trains all
        # n_epochs and publishes the last.
        keep, stop = rule.after_epoch(test_auc)
        if keep:
            best_model_state = {k: v.detach().clone()
                                for k, v in model.state_dict().items()}
            print(f"  [OK] New best AUC: {rule.label_selected_roc:.4f}")
        budget.end_epoch()
        if stop:
            stopped_by = "early_stopping"
            print(
                f"Early stopping after {epoch+1} epochs (no improvement over {rule.monitor.max_round} rounds)"
            )
            break
        if epoch + 1 < config.n_epochs and not budget.room_for_another():
            # Label-free runs only: the last completed epoch is published.
            stopped_by = "time_budget"
            print(f"Stopping after {epoch+1} epochs: another would not fit in "
                  f"_TIME_BUDGET_S={config.time_budget_s:.0f}")
            break

    print(f"\nTraining completed after {epoch + 1} epochs. Upstream's rule selects epoch "
          f"{rule.label_selected_epoch} ({rule.label_selected_roc:.4f})"
          + ("" if rule.label_stop_epoch is None else f" and stops at epoch {rule.label_stop_epoch}"))

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model for final predictions")

    # Score the test split, with the weights the rule kept: the best-AUC
    # epoch's under test_labels, the last epoch's under last_epoch.
    #
    # This used to score every snapshot, training ones included, through a
    # local DygDatasetAll that upstream has no equivalent of. Two things were
    # wrong with that. A result built from the training split is not a held-out
    # measurement, which RESULTS_STANDARD.md requires ("scores must come from
    # the test split"). And DygDatasetAll re-read the pickle and drew a third
    # independent np.random.uniform feature matrix, so the features the model
    # was scored on were not the ones it had been evaluated against all
    # through training.
    #
    # loader_test is upstream's own DygDataset(config, 'test') and is built
    # with shuffle=False, so eval_epoch returns its predictions in dataset
    # order -- which is CSV order, restricted to the tail after split_indices
    # (upstream datasets.py:71-74). eval_epoch already computed and returned
    # these scores every epoch; the run simply discarded them.
    print("\nScoring the test split with the selected checkpoint...")

    # Release the training split first. Each DygDataset is a dense float64
    # padding of its share of the stream, not a view of the pickle, and the
    # train split is the larger one. Holding it through the final pass is what
    # got this run killed with exit code 137 on a 15 GB host: the monitor
    # recorded 6.3 GB in the last sample before the OOM killer arrived.
    del loader_train, dataset_train
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _, final_auc, all_scores, all_labels = eval_epoch(loader_test, model, dev)

    # Load the original CSV to get edge pairs and timestamps
    csv_path = dir_data / f"{config.data_set}_0.5_0.{config.neg}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    graph_df = pd.read_csv(csv_path)
    # Extract edge information: u (source), i (destination), id (timestamp/edge_id)
    edge_list = graph_df[['u', 'i']].values.tolist()  # [[src, dst], ...]
    timestamps = graph_df['id'].values.tolist()  # Edge IDs serve as timestamps

    # Keep the rows the test split covers. Upstream's split is a contiguous
    # tail, so its length locates it; deriving the boundary from that rather
    # than from a copy of upstream's split_indices table means a dataset it
    # splits elsewhere needs no second edit here. The check is fatal on
    # purpose -- a mismatch would otherwise publish scores against the wrong
    # edges, which reads as a result rather than as an error.
    split = len(edge_list) - len(dataset_test)
    if split < 0 or len(all_scores) != len(dataset_test):
        raise RuntimeError(
            f"the test split does not line up with the edge stream: "
            f"{len(dataset_test)} test snapshots and {len(all_scores)} scores "
            f"against {len(edge_list)} CSV rows")
    edge_list = edge_list[split:]
    timestamps = timestamps[split:]
    if track is not None:
        # The labels the model was scored against must be the track's own for
        # the same rows; a shift anywhere upstream would show here first.
        if not np.array_equal(np.asarray(all_labels).astype(int), track["label"][split:]):
            raise RuntimeError("the test split's labels are not the track's labels for "
                               f"rows {split}..{len(track['label'])}")
        timestamps = track["time"][split:].tolist()   # the track's times, not row ids

    print(f"Scored {len(all_scores)} test snapshots "
          f"(CSV rows {split}..{len(edge_list) + split})")
    print(f"Score range: [{all_scores.min():.4f}, {all_scores.max():.4f}]")
    print(f"Test AUC: {final_auc:.4f}")

    print("[OK] Using EDGE_STREAM format (1D) - most memory efficient")

    # Save results using GraFlag format
    # GeneralDyG is a temporal edge anomaly detection method for streaming edges
    # Format: 1D arrays where each index represents one edge occurrence,
    # covering the test split only.
    writer.save_scores(
        result_type="EDGE_STREAM_ANOMALY_SCORES",
        scores=all_scores.tolist(),  # 1D array of scores
        edges=edge_list,  # [[src, dst], ...] - one per score
        timestamps=timestamps,  # [t0, t1, ...] - one per score
        ground_truth=all_labels.tolist(),
    )

    # The whole effective configuration, not just what the .env overrode:
    # most of it is upstream's defaults, and a run is only reproducible if
    # those are on the record too. `injected` names the subset GraFlag set.
    method_parameters = {
        name: value for name, value in vars(config).items()
        if isinstance(value, (int, float, str, bool, type(None)))
    }

    # graflag_runner measures exec time, peak memory and peak GPU from outside
    # the method and its numbers win (_merge_runtime_metadata), so the psutil
    # sampling that used to be here was recorded and then overwritten. psutil
    # was never in this image's dependencies either -- importing it was a
    # latent ImportError.
    writer.add_metadata(
        exp_name=run.experiment,
        method_name="generaldyg",
        dataset=config.data_set,
        method_parameters=method_parameters,
        injected=sorted(injected),
        threshold=None,  # No explicit threshold used
        summary={
            "description": "A Generalizable Anomaly Detection Method in Dynamic Graphs (AAAI 2025)",
            "task": "temporal_edge_anomaly_detection",
            "dataset_info": {
                "name": config.data_set,
                "pickle": str(Path(config.dir_data) / f"{config.data_set}.pkl"),
                "scored_split": "test",
                "scored_samples": len(all_scores),
                "n_anomalies": int(np.sum(all_labels)),
                "anomaly_ratio": float(np.sum(all_labels) / len(all_labels)),
                "pickle_build_s": round(pickle_build_s, 1),
                # A reused pickle's recorded build time (None: not recorded).
                "pickle_charged_s": None if pickle_charged_s is None else round(pickle_charged_s, 1),
                "input": "snapshot track" if track is not None else "upstream CSV",
                **({"track": {k: track['info'][k] for k in ('graph', 'rate', 'data_seed', 'edges_sha256')}}
                   if track is not None else {}),
            },
            "training_info": {
                "total_epochs": epoch + 1,
                "early_stopped": stopped_by == "early_stopping",
                "stopped_by": stopped_by,
                **budget.record(),
                # The AUC over exactly the published scores, in both modes.
                "test_auc": float(final_auc),
                # Upstream's best test AUC is the published number only under
                # test_labels; under last_epoch it sits in the rule's record as
                # label_selected_roc, out of graflag verify's `*auc*` match.
                **({"best_test_auc": float(rule.label_selected_roc)}
                   if config.select == "test_labels" else {}),
                **rule.record(),
            },
            "model_architecture": {
                "gnn": "CensNet",
                "temporal": "Transformer",
                "input_dim": config.input_dim,
                "hidden_dim": config.hidden_dim,
                "n_heads": config.n_heads,
                "n_layers": config.n_layer,
                "dropout": config.drop_out,
            },
        },
    )

    info(f"[OK] _SELECT={config.select}: test AUC {final_auc:.4f} from epoch "
         f"{rule.label_selected_epoch if config.select == 'test_labels' else epoch + 1}"
         f" (upstream's rule: {rule.label_selected_roc:.4f}), results written to "
         f"{writer.finalize()}")


if __name__ == "__main__":
    main()
