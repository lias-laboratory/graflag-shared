# Benchmark protocol

The rules every run of the unsupervised GAD benchmark follows, written down
before the runs they govern. A rule changed after a campaign has started is
recorded with its date and reason in the campaign's notes, and runs made
before the change are kept, not replaced, as Phase A did when its skip rule
widened after 50 runs.

Rules marked *(decided 2026-11-29)* were settled on Phase A's results; those
marked *(decided 2026-12-03)* on the seed reruns. The rest of this file was
decided when it was written, on 2026-12-03.

## Tracks

| Track | Unit scored | Datasets | Methods |
|---|---|---|---|
| Static node | node | 8 BOND graphs: Books, Disney, Enron, Reddit, Weibo (organic anomalies); Cora, Amazon, Flickr (anomalies injected by BOND) | the 17 PyGOD detectors, ADA-GAD, DiffGAD, RARE, HUGE-GAD |
| Static node, cost | node | the 6 generated graphs (`bond_gen_*`), seed 0 only | as above |
| Edge stream | edge | DARPA, ISCX | MIDAS, MIDAS-R, MIDAS-F, AnoEdge-G, AnoEdge-L, F-FADE |
| Graph stream | time window | DARPA, ISCX | AnoGraph, AnoGraph-K |
| Dynamic snapshot | edge or node per snapshot | Phase B (below) | TADDY, AddGraph, StrGNN, GeneralDyG, GADY, SLADE |

Static graph-level detection is out of scope; graph-level detection on
streams is in *(decided 2026-11-29)*.

Methods are compared only within a track, and only over the same unit: a
window-level AUROC and an edge-level AUROC on the same stream are different
measurements, even when they come from one method's variants.

## Data and splits

**Static node.** Transductive and unsupervised: a method sees the whole graph
without labels and scores every node (`scored_split: all_nodes`); the labels
reach only the evaluator. The injected anomalies are BOND's fixed files, so a
seed changes the method, never the data. **Every method on a dataset is
evaluated against the same positives**, any non-zero `y` *(decided
2026-12-03)*: BOND encodes the anomaly type in the label bits, and a method
whose default evaluates a subset (RARE's `_TASK=struct-anomaly`, the
structural anomalies only: 70 of Cora's 138) is run with the full labels for
the main tables. Its subset row is shown separately and not ranked.

**Edge and graph streams.** Online: each edge (or window) is scored once, in
stream order, with labels used only by the evaluator. F-FADE scores no edge
before its setup prefix (`stream_suffix`), so each table lists the number of
scored edges per method. A supplementary table restricts every edge-stream
method to the edges F-FADE scores, so that one comparison is over identical
edges; it is computed from the published scores, not by rerunning.

**Dynamic snapshot.** The integrated methods each split differently today
(train fractions of 0.5, 0.5, 0.7, 0.8 and 0.85, and GeneralDyG its authors'
preprocessed copy), and TADDY and GADY inject
their own anomalies, so their published numbers are not comparable with each
other. Phase B fixes, per dataset, one copy of the graph shared by every
method (`opt-canonical`), one anomaly regime named in the table, organic or
injected at 1, 5 and 10% by one shared generator (`opt-regimes`), and one
temporal split: the first 50% of snapshots for training and the rest for
testing, the TADDY and AddGraph convention. A method is scored on the test
snapshots only. No Phase B run counts until these three exist.
The organic regime is the three JODIE streams, MOOC, Wikipedia and Reddit,
labelled by JODIE's `state_label`, with every interaction kept: the injected
regime's first-occurrence cleaning would drop most of their labels
(`datasets/SNAPSHOT_TRACK.md`, "The organic regime") *(decided 2026-12-11)*.
Only a method whose adapter reads repeated pairs runs on them; the others are
refused by the track's reader.

## Configuration

Each method runs at one configuration for every dataset in its track: the
defaults in its `.env`, which are its authors' published defaults, or
PyGOD's for the PyGOD detectors. There is no per-dataset tuning, because an
unsupervised method has no labels to tune on, and tuning on the test labels
is the bias this protocol exists to prevent.

Where an author's code itself selects on test labels (DiffGAD's timestep,
GADY's and GeneralDyG's epoch), the table gives the number as published and a
number without the selection, side by side (`opt-leakage`).

A parameter study, where reported (the bucket counts of AnoGraph and MIDAS,
`opt-prime-buckets`), is a supplementary table that gives the full range over
the values tried, never the best of them.

## Seeds and reproducibility

- **Five seeds, 0 to 4** *(decided 2026-11-29)*. Phase A's median standard
  deviation over seeds was 0.006, but 11 cells were above 0.05, all on graphs
  with organic anomalies.
- **The seed reaches every process that draws** *(decided 2026-12-03)*. A
  binary gets it as an argument, as `srand(seed + 1)` because glibc reads
  `srand(0)` as `srand(1)`; a Python subprocess seeds itself. After each
  campaign, `validation/seed_check.py` hashes the published scores and lists
  the configurations whose seeds all agree, the seeds that coincide, and any
  seed that gave two results.
- **A method whose five seeds publish one score vector is reported as
  deterministic**, with standard deviation 0, not as five draws (SCAN and
  RADAR by design; ANOMALOUS on Books, see its README).
- **One seed gives one result.** Each campaign repeats one seed of every
  method suspected of run-to-run variation three times, on different nodes.
  A method whose repeats differ is fixed where the cause is ours (F-FADE ran
  torch with 20 threads; it now runs single-threaded, `_THREADS=1`), and
  otherwise reported with its repeat spread beside its seed spread. Score
  differences that leave AUROC unchanged to four decimals are tolerated (DMGD
  differs by up to 2.6e-6 between runs at one seed).

## Budget and placement

- **4 h of running time per run** *(decided 2026-11-29)*; waiting for a GPU
  does not count. If a configuration's first seed runs out of time or memory,
  its other seeds are recorded as skipped: the memory a run needs depends on
  the graph, not the seed.
- **One 15 GB GPU slice and 98 GB of RAM per run**, what each node has.
  Out of time and out of memory are results and appear in the main tables,
  under this stated budget *(decided 2026-11-29)*.
- **Every run alone on its node, CPU runs included** *(decided 2026-11-29)*,
  so that run times are comparable and `peak_gpu_mb`, which `nvidia-smi`
  measures for the whole device, is the run's own.
- **Each image is built once per campaign**, from a share checked against the
  release before the first run, and every job records the node it ran on.

## Metrics

From `graflag_evaluator`, computed on the published scores:

- **AUROC**, the primary metric, and **AUPRC** (average precision);
- **Recall@k** with k the number of anomalies, which equals Precision@k at
  that k; tied scores count by their expected number of true positives;
- **cost**: running time, peak RAM of the whole process tree and peak GPU
  memory, all measured by `graflag_runner`, not reported by the method. A
  method run single-threaded for reproducibility (F-FADE) is marked so.

`best_f1` picks its threshold with the labels, so it is an oracle number and
stays out of the main tables. Non-finite scores are excluded and counted
under `filtering`; `-1` and `-2` are excluded only where a result declares
them markers.

## Reporting

- Per track and dataset: mean and standard deviation over seeds, the number
  of scored samples, and cost.
- A run counts as a result only once it is evaluated and passes `graflag
  verify`. A run that fails verification is reported with the check it
  failed (a constant score, scores of zero), never with its AUROC.
- Out of time, out of memory and failed runs stay in the tables as what they
  are. Nothing is imputed for them.
- **A run that never started** *(decided 2026-12-04, when the seven
  label-free DiffGAD runs it covers were rerun, before any of their results)*.
  A service whose container was never created leaves no status at all; the
  runner writes `running` the moment it starts. Such a run is a deployment
  failure, not an outcome of the method, and is rerun unchanged; the rerun
  takes its place (`benchmark/tables.py`, `never_started`). The same holds
  for a service graflag could not create at all, which it records as failed
  with "Could not create the service" *(decided 2026-12-16, when three
  campaign-3 creates were cut off by a dropped connection, before they were
  rerun)*. A run that started, including one stopped at its time limit, keeps
  its outcome and is never rerun until it passes.
- Average ranks and critical-difference diagrams (Friedman test, then
  Nemenyi) are computed per track over the datasets every compared method
  finished, and each method's coverage, the datasets it finished, is shown
  beside them, so that a method is not ranked well for skipping hard graphs.
- **One anomaly regime per table** *(decided 2026-12-10, `opt-regimes`, after
  Phase A's and campaign 1's results)*. Every dataset has one regime
  (`REGIME` in `benchmark/tables.py`): organic, the labels the data came with
  (Books, Disney, Enron, Reddit, Weibo; the labelled attacks in DARPA and
  ISCX), or injected (BOND's Cora, Amazon and Flickr and its generated
  graphs; the snapshot track). Each table heading names one regime, so the
  static node tables are split in two, and a table over both is refused. The
  static node rank tests above, over both regimes, stay as fixed and say so;
  the ranks within each regime are shown beside them, not instead of them.
- **Methods that select on test labels** *(decided 2026-12-03)*. Where a
  method's own code picks what it publishes by the test labels (DiffGAD's
  timestep), it gets a second configuration that picks without them
  (DiffGAD: the mean over its 500 timesteps), run under this protocol. The
  label-free configuration is the method's row in rank tests; the
  as-published one is shown beside it, marked as selected on test labels,
  and kept out of rank tests. *(2026-12-06, before any run with it.)*
  GeneralDyG's label-free configuration trains its default 200 epochs with
  no early stopping (upstream stops on the test AUC) and publishes the last
  epoch (`methods/generaldyg/README.md`). GADY's, likewise, trains its
  configured 50 epochs with no early stopping (upstream stops on the test
  AP) and publishes the last (`methods/gady/README.md`). *(2026-12-10,
  before any campaign run with either.)* A label-free run stops sooner when
  another epoch would not fit in its 4 h, less 15 min for scoring and
  writing the results, and publishes the last epoch it completed. Check runs
  measured 131 to 136 s per GeneralDyG epoch on btc_alpha, so 200 epochs
  (about 7.4 h) would have run out of time on every run; the check runs also
  showed one run's per-epoch test AUC, which this rule does not read.
- **A preprocessing cache counts against the budget** *(decided 2026-12-06)*.
  GeneralDyG builds a pickle from the input and the seed (about 2 h on
  btc_alpha) and reuses it on a later run with the same input and seed. A
  run that reuses one is given 4 h minus the recorded time of the build it
  reused, so the budget covers the build for every run whatever order they
  ran in.
- **Reference detectors** *(decided 2026-12-03, before any of their runs)*.
  The static node track carries four reference rows from `methods/baselines`:
  random scores, node degree, and Isolation Forest and LOF on the node
  features. They run under this protocol like any method (all eight graphs,
  seeds 0-4, one run per node). Each score's direction is fixed in the code,
  and an AUROC below 0.5 stays as measured. They appear in the main tables
  but not in the rank test of the detectors, whose result therefore does not
  depend on them. A second analysis compares each detector with each
  reference over the graphs both scored: wins, ties (mean AUROC equal to
  three decimals) and losses, and a two-sided exact Wilcoxon signed-rank
  test. These are reported uncorrected and read as descriptive: with eight
  graphs the smallest attainable p is 2/256 = 0.0078.
- Every number in a table or figure is generated from the campaign records by
  the table scripts (`opt-tables`), never typed.

## Records

Raw campaign records (`*/private/`) stay untracked: they name the cluster's
nodes. What is published from them goes through `clusterenv.assert_private`
first, and nodes are named node-1 to node-3.
