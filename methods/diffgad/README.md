# DiffGAD

A Diffusion-based Unsupervised Graph Anomaly Detector (ICLR 2025).

Upstream: https://github.com/fortunato-all/LJH_DiffGAD

## What runs

Upstream's code at the commit `SOURCE_REF` pins. `train_graflag.py` constructs
the authors' `DiffGAD` transform and calls it; it does not reimplement the
method. The method is **unsupervised** — no label is used to train the
autoencoder or the diffusion model.

## The authors' per-dataset configuration is loaded

Upstream ships one tuned config per dataset under `configs/` and `main.py`
reads it before constructing anything. The values differ materially between
datasets -- `books` uses `ae_alpha: 0.5` and `weight: 2.0`, `weibo` uses `0.8`
and `1.0` -- so `train_graflag.py` loads `configs/<dataset>.yaml` the same way
rather than running on generic defaults. A missing config raises, naming the
datasets upstream ships one for; publishing a number from an untuned
configuration would not be publishing DiffGAD.

`hid_dim` is deliberately empty in every shipped yaml, because
`DiffGAD.forward()` derives it from the feature count
(`2 ** int(log2(num_features) - 1)`). It is forwarded as `None` so that
derivation still happens. The `.env` therefore declares only the knobs the
authors' config does not own; `--params AE_ALPHA=0.5` still wins, applied on
top of the loaded config.

## The dataset is staged, not converted

`forward()` calls `pygod.utils.load_data(self.dataset)` with no `cache_dir`,
which resolves to `~/.pygod/data/<name>.pt`. The integration copies the mounted
GraFlag dataset there under the bare name upstream uses (`bond_weibo` becomes
`weibo.pt`) rather than patching upstream's data path.

`stage_dataset()` raises when the mounted directory holds no `.pt`, because
`load_data()` **downloads** a dataset that is absent — a silent failure would
train on an unpinned copy from the internet while looking entirely normal.

## The published number is not a clean held-out measurement

This is the thing to read before comparing DiffGAD's AUC with anything else.

`sample()` walks 500 diffusion timesteps. At each one it decodes, computes a
per-node score, and measures that score's AUC **against the labels**. What it
reports is `np.max` over those 500 AUCs, and the scores this integration
publishes are the ones from `argmax` of the same list.

So the timestep is selected using the labels the AUC is then measured on. There
is no validation split anywhere in the method to select it on instead. That is
upstream's protocol and changing it would change what DiffGAD does, so it
stands — but the number is an upper bound over 500 candidates, not a held-out
measurement, and comparing it against a method that selects nothing on test is
not comparing like with like.

`metadata.summary.training_info` records `selected_timestep` and
`timestep_selected_on: "test_labels"` so the property travels with the result
instead of living only here, and `auc_roc`, the AUC upstream printed for the
published scores, which is what `graflag verify` checks them against.

**And it is one trial of twenty.** `forward()` runs `sample()` in a loop of
`num_trial = 20`: each trial retrains both diffusion models on the shared
autoencoder, selects its own best timestep against the labels, and contributes
that maximum. What upstream prints, and what its paper reports, is the mean
and standard deviation over the 20 maxima, with the best one in parentheses
(`Final AUC: 0.6715±0.0230 (0.7228)` on `bond_books`). `selected_scores` is
overwritten by every trial, so the scores GraFlag publishes are the **last
trial's**, at its selected timestep. Their AUC is that trial's maximum, one
draw from the distribution upstream averages -- not upstream's headline
number, and not its best trial. `training_info.trial_auc_roc` records all 20
maxima and `published_trial` which one was published, so a reader can compute
upstream's summary and see where the published trial sits in it.

## A label-free configuration

`_SELECT=mean_over_timesteps` publishes the mean of the 500 per-timestep score
vectors of the last trial instead of the one with the highest AUC. It looks at
no label, so its AUC is a measurement rather than an upper bound. The training,
the 20 trials and the 500 timesteps are exactly upstream's; only the choice of
which computed scores to publish differs, and that choice is GraFlag's, not the
authors'. Each timestep is a noise level (the latent is noised to level t, then
denoised in `_SAMPLE_STEPS` steps and decoded), so there is no final step that
a sampler would naturally output; averaging the 500 picks none of them.

The same run records, for its published trial, the timestep and AUC upstream's
rule would have chosen (`label_selected_timestep`, `label_selected_roc`) and
the AUC at every timestep (`roc_by_timestep`), so the selection gain is
measured on one training rather than across two. Those keys avoid the substring
`auc` on purpose: `graflag verify` accepts a run when any scalar `*auc*` value
in the summary matches the evaluator, and the label-selected AUC must not be
the value a wrong score vector gets checked against.

The rule was fixed on 2026-12-03, before any run with it.

**Result** (2026-12-03 and 04, `benchmark/label_free/`). The configuration
ran at seeds 0 to 4 on the five graphs, under the benchmark protocol, and
`benchmark/label_free/compare.py` reads each run's own record. All 20 runs on
Books, Disney, Enron and Reddit completed and passed `graflag verify`. Weibo's
seed 0 ran out of its 4 h, as the as-published run had, so its other seeds
were skipped. Seven of the 20 first failed to start: one node's NVIDIA kernel
driver no longer matched its user-space library, and the container could not
be created. Once the node was repaired they were rerun, unchanged, as
`benchmark/label_free/private/rerun-jobs.json`.

| Dataset | Label-free AUROC, 5 seeds | As published, 5 seeds | Gain from selecting on the labels, same run (min to max) |
|---|---|---|---|
| `bond_books` | 0.569 +- 0.058 | 0.634 +- 0.078 | +0.060 (+0.042 to +0.091) |
| `bond_disney` | 0.514 +- 0.006 | 0.538 +- 0.007 | +0.025 (+0.023 to +0.028) |
| `bond_enron` | 0.592 +- 0.029 | 0.636 +- 0.001 | +0.044 (+0.005 to +0.072) |
| `bond_reddit` | 0.558 +- 0.004 | 0.562 +- 0.001 | +0.004 (+0.001 to +0.008) |

Picking the timestep by the test labels raised the AUROC in every run, by
0.001 to 0.091. The mean over timesteps scores like a typical single
timestep: in the median run 56% of the 500 timesteps scored above it (1% to
77% across runs). So the gain is what an oracle choice among 500 candidates
adds, not a cost of averaging.

Each run's label-selected AUROC can also be checked against the as-published
run at the same seed, a separate training on the image built before the
patch's label-free lines. On Disney, Enron and Reddit the two agree to 0.003.
On Books they differ by up to 0.036 (seed 2: 0.665 against 0.701): two
trainings at one seed do not give the same maximum there. The same-seed
repeats measured DiffGAD on Disney only.

## The patch

`patches/expose-scores.patch` adds seven lines to `sample()` -- a list, an
append, three assignments onto `self` (the selected timestep, its scores and
the AUC upstream measured for them), and two for the label-free configuration
(every timestep's AUC, and the mean of the 500 score vectors) -- and one to
`forward()`, which keeps the 20 per-trial AUCs before they become a tensor. Upstream keeps only
`np.max` of the metrics and discards every score vector behind them; GraFlag
publishes the scores a method computed rather than recomputing them.

Applied with `git apply --verbose`, which exits non-zero when the context no
longer matches, so upstream drift fails the build rather than producing an
image whose `selected_scores` is never set.

## No CPU path

DiffGAD calls `.cuda()` unconditionally inside its own sampling loop, so
`_GPU=-1` raises with a message saying so instead of failing later inside the
authors' code with a CUDA error. `graflag run --no-gpu` sets `_GPU=-1` for
DiffGAD as for every method that declares `_GPU`, so that is the run this
check stops: one scheduled without a GPU, which DiffGAD cannot use.

## Labels

BOND encodes the outlier type in the label bits — 1 contextual, 2 structural,
3 both — so `y` is not binary. The published `ground_truth` is `y > 0`, the
convention BOND and `graflag_bond` use.

## Verification

**Verified on `bond_books`** (three-node GPU cluster, 2026-11-17, defaults
above, the authors' `configs/books.yaml`, seed 42, GPU):

| Gate | Result |
|---|---|
| 1. Contract | `tests/test_methods.py` passes |
| 2. Build and run | `exp__diffgad__bond_books__20261117_111400`: completed in 2,253.7 s (20 trials of 500 timesteps), peak RAM 1,337 MB, peak GPU 175 MB |
| 3. `graflag evaluate` | AUC-ROC **0.6743**, AUC-PR 0.0403, over all 1,418 nodes (28 anomalous) |
| 4. `graflag verify` | 0 failed, 2 warned, 2 passed. One warning is `scored_split: all_nodes` (see "Labels" above). The other is that the run records no AUC of its own to cross-check against |

That cross-check was done by hand from the run's log instead: in the 20th
trial, at timestep 92 -- the `selected_timestep` the run recorded -- upstream
printed `pyg_AUC: 0.6743`, the evaluator's number to the four digits upstream
prints. Upstream's own summary for the same run was `Final AUC:
0.6715±0.0230 (0.7228)`; see "And it is one trial of twenty" for why the
published number is neither of those.

That run predates `training_info.auc_roc`. The image rebuilt with it ran the
same configuration on 2026-11-18 (`exp__diffgad__bond_books__20261118_200637`,
node-2, 2,262.4 s, peak RAM 1,342 MB, peak GPU 175 MB; record
`validation/results/diffgad-auc-record.json`), and `graflag verify` now makes
the check itself: 0 failed, 1 warned (`all_nodes`), 3 passed, "evaluator AUC
0.6743 matches the method's training_info.auc_roc".

What that run records about its trials:

| | |
|---|---|
| Published trial | 20 of 20, selected timestep 92 |
| Its AUC-ROC | 0.6743 (upstream measured 0.674293) |
| The 20 trials | mean 0.6729, standard deviation 0.0253, min 0.6427, max 0.7355 |
| Rank of the published trial | 9th of 20 |

Against the first run, same seed: the same selected timestep and the same AUC
to four digits, but not the same scores -- they differ by up to 0.047 -- and
not the same trials (upstream's summary then was 0.6715 +/- 0.0230, max
0.7228). DiffGAD on a GPU does not repeat bit for bit, so its published number
is one draw twice over: one trial of twenty, from one run of many.

Not yet done: the other datasets upstream ships configs for.
