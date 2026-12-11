# What this benchmark claims (agreed 2026-12-10)

Drafted 2026-12-10 and agreed by the owner the same day, as written: these
four claims, in this order, scope first. Each claim names the evidence already in this repository and what the
claim does *not* say. The comparison with earlier benchmarks rests on the four
read in the gap study of 2026-11-23 (BOND, GADBench, UB-GOLD, BAG); a final
literature check is due before anything is submitted.

## 1. Static and dynamic detectors, one protocol, one runner

Static node, snapshot, edge-stream and graph-stream detectors run under the
same written rules (`benchmark/PROTOCOL.md`: configuration, seeds, budget,
placement, metrics, what counts as a result) and the same runner
(`graflag_runner`: parameters, seeding, result file, resource monitor). Every
number in a table is generated from the campaign records (`tables.py`).

Earlier benchmarks each cover one setting: BOND static node (unsupervised),
GADBench static node (supervised and semi-supervised), UB-GOLD graph-level,
BAG dynamic.

*Not claimed:* that methods are compared across tracks. The protocol compares
methods only within a track and over the same unit (node, edge, window).

## 2. The authors' code at pinned commits, so the results are also an audit

44 of the 47 methods run upstream code: 27 clone the authors' repository (or
DyGLib, for the eight `dyglib_*`) at a 40-character commit, and the 17
`bond_*` install PyGOD at one. The contract tests refuse an unpinned clone or a
`sed` on cloned source. The three that do not are declared
`INTEGRATION=reimplementation` (AddGraph, DynWalk, the reference baselines).

Running the authors' code is what found:

- **CONAD trains as DOMINANT** in PyGOD: its contrastive term is
  `MarginRankingLoss(h, h, h_aug)`, a constant with zero gradient; their
  scores differ by at most 1e-4 (`VERIFICATION.md`, `methods/bond_conad/`).
- **OCGNN publishes a constant score**, in every repeat, and fails
  verification each time (`VERIFICATION.md`).
- **Three methods select on test labels**: DiffGAD's timestep, GADY's and
  GeneralDyG's epoch (`PROTOCOL.md`, their READMEs).
- **ADA-GAD's loader downloads its graph** when the mounted file is absent,
  so a failed staging would train on an unpinned copy; the integration
  refuses instead (`methods/ada_gad/README.md`).
- **GADY's outcome depends on the seed** in its own image: seed 0 stops at the
  first generator step on every input, seed 142 trains
  (`methods/gady/README.md`).

*Not claimed:* that every implementation is the paper authors' own. The
PyGOD detectors are PyGOD's implementations (as in BOND), and seven of the
eight DyGLib models are DyGLib's implementations, not their authors' code.

## 3. No ranked configuration selects on test labels

Where the authors' code picks what it publishes by the test labels, a second
configuration that picks without them was fixed before its runs (DiffGAD: the
mean over its timesteps; GADY and GeneralDyG: the last epoch of a fixed
budget). That configuration is the method's row in every rank test; the
as-published number is shown beside it, marked, and kept out of the ranks
(`PROTOCOL.md`, "Methods that select on test labels"). The gap study records
an October 2026 audit that found UB-GOLD keeps the checkpoint with the best
test AUROC.

`graflag verify` checks what a run publishes: scores over the declared test
split, both classes present, scores that vary, and the AUC recomputed from
the published scores equal to the one the method reported.

*Not claimed:* that `graflag verify` detects selection on test labels. It
cannot see how a method chose what it published; the label-free
configurations are what remove the selection. (The tree's wording "checked by
graflag verify" said more than this, and is corrected here.)

## 4. Cost measured the same way for every method

Running time, peak RAM of the whole process tree and peak GPU memory come
from `graflag_runner`'s monitor, never from the method; a method's own figure
is kept apart as `method_reported_*` (DynWalk reported 409 MB where the
monitor measured 907 MB). Every run is alone on its node, so the GPU figure,
which `nvidia-smi` gives per device, is the run's own. Out of time (4 h of
running time) and out of memory are results in the tables, under that stated
budget.

*Not claimed:* that cost is comparable across hardware. It is measured on one
three-node GPU cluster, one GPU slice and 98 GB of RAM per run.

## Decided (2026-12-10)

1. These four claims, in this order. The owner agreed the draft as written.
2. Claim 1, the scope, leads; the audit findings follow it as claim 2.
3. Main text: the findings under claim 2 that change a number a reader would
   use -- CONAD training as DOMINANT, OCGNN's constant score, and the three
   methods that select on test labels (which claim 3 answers). Appendix: the
   integration hazards -- ADA-GAD's loader downloading its graph, and GADY's
   dependence on the seed until `benchmark/gady_seed/` explains it. (Decided
   under the owner's "do best for decisions"; open to change.)
