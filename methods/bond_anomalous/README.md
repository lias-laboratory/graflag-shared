# bond_anomalous

PyGOD's
[ANOMALOUS](https://docs.pygod.org/en/latest/generated/pygod.detector.ANOMALOUS.html#pygod.detector.ANOMALOUS)
detector. A Joint Modeling Approach for Anomaly Detection on Attributed
Networks.

How a bond method is wired -- how `METHOD_NAME` picks the detector, how
`_FOO` becomes a constructor argument, what the scores mean, which
parameters do nothing -- is in [BOND.md](../BOND.md). This file is only
what is specific to this one.

Its parameter set is identical to `bond_radar`'s: no backbone, no batching, no
layer count. Both are matrix-factorisation detectors rather than neural ones.

## Parameters

| Key | Value |
|---|---|
| `_GAMMA` | `1` |
| `_WEIGHT_DECAY` | `0` |
| `_LR` | `0.004` |
| `_EPOCH` | `100` |
| `_GPU` | `0` |
| `_CONTAMINATION` | `0.1` |
| `_VERBOSE` | `0` |

`_CONTAMINATION` and `_VERBOSE` are accepted and recorded but change nothing
in `results.json` -- see BOND.md, "`_CONTAMINATION` does nothing to the
results".

## The seed reaches nothing on Books

Over the benchmark's five seeds, ANOMALOUS published one score vector on
`bond_books`, and seeds 0, 3 and 4 published one on `bond_disney`
(`validation/seed_check.py`). The seed does reach PyGOD: its only random draw
is the weight matrix `w` (`torch.randn_like`), and with standardised features
three seeds give three score vectors on both datasets. On the raw features,
the draw does not survive training:

- The score is `sum(r**2)` per node, and `r` starts from a closed form that
  involves no randomness (`process_graph`).
- `w` reaches `r` only through the loss term `||x - x w x - r||`, whose
  gradient has norm 1 in total. The other term, `gamma * tr(r' L r)`, grows
  with the features, and Books has one column reaching 1.94e5. At
  initialisation it decides the sign of the gradient for 99.5% of `r`'s
  entries on Books and for all of them on Disney, and Adam's step follows
  that sign.
- Each step moves an entry by at most `lr` (0.004), so 100 epochs move it by
  at most 0.4. Books' scores lie around 3.76e10, where float32 values are
  4,096 apart: the 1,418 nodes share 29 distinct scores.

Measured locally with PyGOD at the pinned commit, CPU, PyGOD's defaults:
seeds 0-2 give byte-identical scores on raw Books, and three different
vectors once the features are standardised.

So on Books the published ranking is essentially the closed-form `r_init`,
quantised by float32, and its AUC (0.4273) is that of a score with 29 values,
not of a trained model. GraFlag passes the BOND data as PyGOD distributes
it, unnormalised, and does not change this; it is reported as measured.
