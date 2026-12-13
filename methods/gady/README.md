# GADY

Unsupervised Anomaly Detection on Dynamic Graphs (WSDM 2024) —
<https://github.com/mufeng-74/GADY>

## Upstream's code runs here — but upstream's `train.py` does not

The Dockerfile clones GADY into `/app/src` at the commit `SOURCE_REF` pins, and
`train_graflag.py` imports from it: `model.tgn.TGN`, `modules.GAN.Generator`,
`utils.utils` (`EarlyStopMonitor`, `RandEdgeSampler`, `get_neighbor_finder`,
`get_data_settings`, `GenFGANLoss`, `DiscFGANLoss`) and
`utils.data_processing.get_data`. `data_loader.py` additionally runs
`src/prepare_data.py` and `src/preproc_new.py` as subprocesses. The model, the
generator, the losses, the samplers and the whole data pipeline are upstream's.

The training loop is reproduced here rather than imported, because upstream's
`train.py` cannot be run at this commit:

```python
# train.py:100-102 -- and no --alpha/--betaa/--gamma is ever declared
alpha = args.alpha
betaa = args.betaa
gamma = args.gamma
```

`argparse` produces no `alpha` attribute, so the module raises
`AttributeError` before it reaches any training code. The loop in
`run_gady_training` follows `train.py:244-272` step for step; the differences
that remain are listed under "Where this loop and upstream's differ".

## The loop this replaced had never executed a batch

Every one of these was in the integration, and each one is downstream of the
last, so only the first ever showed up in a log. Recorded because the shape
repeats: a method can look integrated, be tested by nothing, and be wrong in
six places at once.

| # | What it did | What happened |
|---|---|---|
| 1 | built `Generator(...)` and never passed it to `TGN(...)` | `discriminator.Generator` stayed `None`; the first batch died on `.eval()` — `AttributeError: 'NoneType' object has no attribute 'eval'` |
| 2 | `criterion_disc(pos_prob, neg_prob2, args.alpha)` | `DiscFGANLoss.forward(d_out_fake, d_out_real)` takes two arguments, and the two it was given were the wrong way round |
| 3 | called `compute_neg_edge_probabilities` without `next_V`/`next_R` | both functions end with `self.V, self.R = next_V, next_R` (`tgn.py:366,385`), so the model's positional encodings became `None` and the next batch raised on `discriminator.V + …` |
| 4 | `eval_edge_prediction(model=…, test_data=…, train_data=…, args=…, test_rand_sampler=…, partition_size=…, device=…)` | upstream's signature is `(model, negative_edge_sampler, data, n_neighbors, batch_size=200, vs=None, rs=None)` returning `(ap, auc, vs, rs)` — a `TypeError`, and an AP reported as an AUC if it had not been |
| 5 | never called `discriminator.to(dev)` | `TGN.__init__` moves the feature matrices itself but not its parameters, so a GPU run would have hit "Expected all tensors to be on the same device" |
| 6 | published `1 - P(edge)` as the score | `DiscFGANLoss` drives a real edge toward 0 and a generated one toward 1, so the raw output *is* the anomaly score — the published scores were inverted |

Three more were silent rather than fatal: the neighbour finder was never
switched to `full_ngh_finder` for evaluation, so the model scored test edges
without seeing test-time neighbours; `reset_VR()` was never called, so each
epoch began on the previous one's encodings; and the positional-feature
savepoint was re-read once per batch instead of once per partition.

## Where this loop and upstream's differ

- **Evaluation is `evaluate_test_split`, not `eval_edge_prediction`.** Same
  batching, same `model.V + vs[k]` accumulation, same per-batch mean of AP and
  AUC — it additionally keeps the per-edge probabilities, which `results.json`
  needs. Computing them in a second pass would score a different V/R state than
  the AUC printed beside them.
- **A batch with one class present is skipped for the metric, not fatal.**
  Upstream lets `roc_auc_score` raise.
- **Two AUCs, by definition.** The `best_auc`/`mean_auc` this method records
  are upstream's statistic, the mean of per-batch AUCs over consecutive batches
  of `_BS` (200) test edges. `graflag evaluate` computes one AUC over every
  published score, which is a different number for the same scores: on the
  three-node GPU cluster (2026-11-17, `gady_email_dnc`, 50 epochs, early-stopped after 8) 0.9810 against
  0.9788. The summary declares `auc_batch_size`, and `graflag verify`
  recomputes the batch mean from the published scores: 0.9809881184222453,
  equal to the reported `best_auc` in every digit. Quote the evaluator's
  number beside other methods; quote `best_auc` beside the GADY paper.
- **`discriminator.memory.detach_memory()` after every batch.** Not upstream's;
  without it the second backward pass raises "trying to backward through the
  graph a second time".
- **`d_optimizer` is built without the generator's parameters.** Upstream passes
  it all of `discriminator.parameters()` (`train.py:153`), and the generator is a
  submodule of the discriminator, so the same 440,074,746 parameters sit in both
  optimizers. Torch 1.9's `zero_grad()` zeroes gradients instead of clearing
  them, so from the second batch on those parameters have zero-valued grads
  rather than `None`, and Adam -- which allocates state for any parameter with a
  gradient -- builds a second 3.3 GiB `exp_avg`/`exp_avg_sq` pair for them. That
  is what exhausted an 11.6 GiB card here, inside `d_optimizer.step()`, with
  9.64 GiB allocated and 102 MiB requested. The duplicate state never moved a
  weight: under a zero gradient `exp_avg` stays zero, `weight_decay` is 0 and
  `amsgrad` is off, so every update it computed was exactly 0. Holding the
  generator out of `d_optimizer` changes no number and frees the 3.3 GiB.
- **`_ALPHA`, `_BETAA` and `_GAMMA` are wired** to `GenFGANLoss(alpha_, beta_)`
  and `DiscFGANLoss(gamma_)`. Upstream names the same three values and uses
  none of them, in the lines that stop its `train.py` from running at all, so
  there is no upstream behaviour to be faithful to. The values in `.env` are
  GADY's published ones; `_BETAA=10` against the library default of 15 is the
  one place they disagree.
- **`--mode 1` (ablation) follows `train.py:274-289`**: random negatives from
  `RandEdgeSampler` and a BCE with real edges as class 0. It previously used
  `-log(pos_prob)`, which is not that ablation.

## The edge features are one row short

Upstream numbers edges from 1 — `prepare_data.py` appends
`idx_list = [int(x)+1 for x in range(np.size(all_data, 0))]` as the index
column — and then sizes the feature matrix to one row per edge,
`edge_features = np.zeros((data_full.shape[0], 172))`. The last edge's index is
exactly one past the end of the array two different call sites index with it:
`tgn.py:421` for the message it builds, and `embedding_module.py:131,205` for
every neighbour the finder returns.

Training never reaches it. The train split stops at 70%, and `train_ngh_finder`
is built from that split alone, so no index it produces exceeds the array.
Evaluation swaps in `full_ngh_finder`, which is built from the whole stream, and
the read goes off the end.

It surfaced as `RuntimeError: CUDA error: device-side assert triggered` pointing
at `memory.py:40`, `self.memory[node_idxs, :]` — a line that is correct, on an
array that is correctly sized. CUDA kernels report asynchronously: the
out-of-bounds gather launches, returns, and the next indexing operation is the
one that synchronises and raises. Nothing in the traceback named the edge
features. On `gady_email_dnc` it took a full epoch and most of an evaluation
pass to arrive, 38,544 edges against 38,544 rows.

`train_graflag.py` now sizes the matrix from the indices that will be used,
`max(full_data.edge_idxs) + 1`, and logs when it pads. The features are all
zeros, so the added row changes no number this method produces; it only makes
the last edge indexable. The check is written as a comparison rather than a
fixed `+ 1` so a dataset whose indices start at 0 gets no padding and no
message.

The re-run logged `[INFO] Edge features sized 38544 for edge indices up to
38544; padding to 38545 rows`, cleared the evaluation pass that had raised, and
finished both epochs — `auc_roc` 0.9770 from `graflag evaluate`, the first
number this method has produced here. Epoch 1's losses came back identical to
the run that died: discriminator 1.0330, generator 18.2169. That equality is
the evidence for "changes no number" — the padded row is never read during
training, and the split that does read it is the one that used to crash.

## Parameters that do nothing

`INERT_PARAMS` in `train_graflag.py` is the list, and setting any of them off
its default prints a `[WARN]` naming it:

| Parameter | Why it is inert |
|---|---|
| `_LR` | GADY trains two optimizers, on `_LR_D` and `_LR_G`. Upstream declares `--lr` (`train.py:33`) and never reads it either. |

It stays in the `.env` and in `results.json` deliberately: dropping a key would
make a `--params LR=...` sweep look like it worked while every run came back
identical.

`_LR_G`, `_LR_D` and `_BETAA` were on this list until the adversarial loop was
restored. They are live now.

## Booleans are spelled out

`_USE_MEMORY=true`, not `_USE_MEMORY=`. The empty spelling used to work through
`--pass-env-args`, which turns an empty value into a bare `--use_memory` flag
that argparse read as `True`. `graflag_runner.params()` reads an empty string
as `False`, so the old spelling would have turned memory off without saying so.
Every flag in this `.env`, including the commented-out ones, now takes an
explicit `true`.

`_USE_MEMORY=false` is untested. Every `memory` call in the loop is now guarded
by it, but nothing has run that path.

## Parameters

`_GPU=-1` selects CPU. Note that upstream's `preproc_new.py` is handed the same
`-1` as a subprocess argument and may not honour it; the script warns when it
passes one.

`_SEED` seeds `random`, numpy and torch before training. It does **not** reach
the anomaly injection, which happens earlier in the `src/prepare_data.py`
subprocess under upstream's own seeding.

## Datasets

`DATASET_CONFIG` in `data_loader.py` maps three datasets; the `gady_` prefix is
stripped from the mounted folder name.

| Dataset | Raw file | Format |
|---|---|---|
| `gady_uci` | `uci` | whitespace `src dst label ts` |
| `gady_btc_alpha` | `soc-sign-bitcoinalpha.csv` | `src,dst,rating,ts` |
| `gady_email_dnc` | `email-dnc.edges` | `src,dst,ts` |

Like `taddy`, **this method injects its own anomalies** — `prepare_data.py`
generates the test split at `_ANOMALY_PER` — so it does not use the
`*_snapshot` datasets that carry pre-built labels.

Upstream's `get_data_settings` (`utils/utils.py:5`) knows exactly four names —
`uci`, `btc_otc`, `btc_alpha`, `email_dnc` — and falls off the end of its
`if/elif` chain for anything else, raising `UnboundLocalError`. A fourth
dataset needs an entry there, not just one in `DATASET_CONFIG`.

### The snapshot track

`snap_uci_*`, `snap_btc_alpha_*` and `snap_btc_otc_*`
(`datasets/SNAPSHOT_TRACK.md`) are also accepted; `snap_digg_*` is not,
since upstream has no settings for `digg`. On a track dataset
`data_loader.write_track_data()` takes the place of `prepare_data.py`: the
track is already cleaned, split and injected, so it is written out in the
format `prepare_data.py` produces and `preproc_new.py` and training run
unchanged. Rows are `[u, i, ts, label, idx]` with the label inverted (1 for
a normal edge, as upstream stores it; `get_data` flips it back), edge
indices from 1 over the whole stream, and node ids shifted to start at 1, as
upstream's raw files do. Training is the track's training snapshots, test the
rest, so `_TRAIN_PER` plays no part, and `_ANOMALY_PER` is set to the track's
rate. The summary records `input: "snapshot track"` and the track's graph,
rate, data seed and `edges.csv` sha256.

#### A local check that measured the wrong environment

On 2026-12-06 GADY was run locally, one epoch at seed 0, on
`snap_uci_inj10`, `snap_btc_alpha_inj10` and `snap_btc_otc_inj10`, and
stopped a few seconds into its first epoch each time, with CUDA's assertion
`input_val >= zero && input_val <= one` at `g_losses.append(g_loss.item())`.
A hook on `GenFGANLoss` showed why: at the first generator step all four
generator outputs had zero spread across the batch, so the loss's `beta / DL`
was infinite and the generator's weights turned NaN.

Those runs used a local image with torch 2.4.0, not this method's image,
which pins torch 1.9.0. The same hooked check on `gady_email_dnc` in that
image collapses the same way, at the same step, while this method's own
image trains on `gady_email_dnc` on the cluster with a finite generator loss
(18.2169 in epoch 1, `exp__gady__gady_email_dnc__20261117_111838`). The
local failures therefore describe the environment they ran in, not GADY.
They were recorded here for a few hours as GADY's behaviour on the track
(commits 7660001 and b75763b) and are withdrawn; what GADY does on the track
is what its runs in its own image show (`benchmark/snapshot_track/`). A
check of a method belongs in the method's image.

#### In this method's own image, the seed decides

On the three-node GPU cluster, in this image (torch 1.9.0), one epoch unless
stated:

| Input | `_SEED` | Outcome | Experiment |
|---|---|---|---|
| `snap_uci_inj10` | 0 | stopped in epoch 1 (as published; label-free, 3 epochs, likewise) | `exp__gady__snap_uci_inj10__20261206_114137`, `..._115024` |
| `snap_btc_alpha_inj10` | 0 | stopped in epoch 1 | `exp__gady__snap_btc_alpha_inj10__20261210_093648` |
| `snap_btc_otc_inj10` | 0 | stopped in epoch 1 | `exp__gady__snap_btc_otc_inj10__20261210_095644` |
| `gady_uci` (upstream's preparation) | 0 | stopped in epoch 1 | `exp__gady__gady_uci__20261210_093644` |
| `gady_btc_alpha` (upstream's preparation) | 0 | stopped in epoch 1 | `exp__gady__gady_btc_alpha__20261210_093646` |
| `gady_email_dnc` | 0 | stopped in epoch 1 | `exp__gady__gady_email_dnc__20261210_104103` |
| `snap_uci_inj10` | 142 | completed, verify 0 failed: 7,521 scores, 683 anomalies, AUROC 0.8338 (`best_auc` 0.8518) | `exp__gady__snap_uci_inj10__20261210_104107` |
| `gady_uci` (upstream's preparation) | 142 | completed, verify 0 failed: 19,747 scores, 1,796 anomalies, AUROC 0.9213 (`best_auc` 0.9357) | `exp__gady__gady_uci__20261210_104105` |
| `gady_email_dnc` | 142 | completed, 50 epochs early-stopped after 8 (2026-11-17) | `exp__gady__gady_email_dnc__20261117_111838` |

Every stop is the same CUDA assertion, `input_val >= zero && input_val <= one`
(an input to `GenFGANLoss`'s BCE outside [0, 1]), surfacing at
`g_loss.backward()` or at the next CUDA call. The failure follows the seed,
not the input: seed 0 stops GADY at its first generator step on every input
tried, upstream's own preparation and `email_dnc` included, and seed 142, the
`.env` default, trains on `uci` from either preparation. A probe in this image
(`benchmark/gady_seed/`, 2026-12-11, `snap_uci_inj10`, first generator step)
measured why. At both seeds the generator's final `Tanh` is saturated on every
unit and three of its four outputs are zero over the whole batch; only the
fourth, ten time columns with values up to 1.08e9, can vary. At seed 0 all ten
are constant across the batch, so `DL` is 0, `beta / DL` is infinite and so is
the loss; at seed 142 six of the ten vary, `DL` is 0.40 and the loss is finite
(25.66). The seed decides whether any generated column varies at all. The
snapshot track's campaign runs seeds 0 to 4 as fixed before these checks
(`benchmark/snapshot_track/make_jobs.py`); a seed at which GADY stops is a
failed run in its tables, kept as it is (`benchmark/PROTOCOL.md`: a run that
started keeps its outcome).

In the snapshot track's campaign 2 (2026-12-10 to 2026-12-13) seed 0 failed
with this assertion on all nine datasets, as published and label-free alike
(18 runs), and seeds 1 to 4 completed and verified on all nine (72 runs). Its
table cells therefore average four seeds and say so.

## Scores

`EDGE_STREAM_ANOMALY_SCORES`. The score is the discriminator's output from
`compute_edge_probabilities`, unmodified: `DiscFGANLoss` trains a real edge
toward 0 and a generated one toward 1, so it already rises with anomalousness,
the same direction as the injected-anomaly labels and as upstream's own
`roc_auc_score(true_label, pos_prob)`. **No inversion is applied and none is
needed.** Scores cover the test split only.

The published scores come from the checkpoint the early stopper selects on —
the epoch with the best test AP, across every run — so they and
`metadata.summary.training_info.best_auc` describe the same model. `best_auc`
is that epoch's AUC, not the maximum over epochs: a maximum taken from a
different epoch than the scores would make `results.json` and the summary
disagree.

The AUC `graflag evaluate` reports is still not identical to `best_auc`.
Upstream's metric is the **mean of per-batch AUCs**; the evaluator computes one
AUC over all the scores at once. They answer different questions and both are
correct. `best_auc` is in the summary for comparison with the paper; the
evaluator's number is the one to compare across methods.

The last evaluation batch is dropped when `pos_features` holds one entry fewer
than there are test batches, which is how upstream's own loop is written
(`range(num_test_batch - 1)`). The scores then cover every test edge except
that final partial batch.

## A label-free configuration

`_SELECT=last_epoch` trains the configured `_N_EPOCH` (50) with no early
stopping and publishes the last epoch's scores. Upstream's rule
(`train.py:177, 320-342`) reads the test labels twice: it keeps the epoch
with the best test AP and stops after `_PATIENCE` (5) epochs without
improving on it. This removes both and changes nothing else.
`_SELECT=test_labels`, upstream's rule, stays the default and is what every
run above used. The rule is `epoch_rule.py`, the same as GeneralDyG's; it was
fixed on 2026-12-06, before any run with it, under the benchmark protocol's
rule for methods that select on test labels (`benchmark/PROTOCOL.md`).
`_N_RUNS` other than 1 is refused under `last_epoch`: across runs upstream
keeps the best AP as well, and a label-free choice among runs is not defined
here.

Upstream's rule is replayed over the epochs that ran: each entry of
`training_info.runs` records the `selection` -- `label_selected_epoch`,
`label_selected_ap` and `label_selected_roc` (the epoch upstream's rule would
have published, its AP and its batch-mean AUC), `label_stop_epoch`, and the
per-epoch `ap_by_epoch` and `roc_by_epoch` -- so a `last_epoch` run measures
the gain from selecting on the labels on its own training. None of those keys
contains `auc`, so `graflag verify` cannot match a wrong score vector against
the label-selected value. Under `last_epoch` the published epoch's numbers are
`test_auc` and `test_ap`; `best_auc` and `best_ap` appear only under
`test_labels`, where they describe the published epoch.

`_TIME_BUDGET_S` (default 0, none) bounds a `last_epoch` run in seconds of
running time from the script's start, data preparation included: before
each epoch after the first, the run stops if the time so far plus the
longest epoch yet and a quarter more would pass the budget, and publishes
the last epoch it completed. It is refused under `test_labels`. Each run's
entry records `stopped_by` (`epochs`, `early_stopping` or `time_budget`),
`time_budget_s` and `epoch_s`. GADY's epochs took 5.5 min on
`gady_email_dnc` (2026-11-17), so its 50 come to about 4.6 h there. The
budget is `epoch_rule.TimeBudget`, shared with GeneralDyG, and was added on
2026-12-10 before any campaign run with `last_epoch`.

## Logs

`setup_logging` writes to `log/` inside the container, which is not on the NFS
share — that file does not survive the run. `method_output.txt` in the
experiment directory is the record that does.
