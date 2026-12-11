# Why GADY stops at some seeds (a probe, not a result)

In its own image GADY stops at its first generator step at seed 0 on every
input tried, and trains at seed 142 (`methods/gady/README.md`, "In this
method's own image, the seed decides"). This probe asks what differs inside
the generator between the two seeds. It is for understanding only: nothing it
prints enters a table, and the campaign's GADY runs keep their outcomes.

- `sitecustomize.py` loads before GADY's code and describes the first
  generator steps: upstream's `GenFGANLoss` and its two terms (the BCE term
  and `beta / DL`, with each generator output's share of `DL`), the
  discriminator output's range, whether the generator's final `Tanh`
  saturates, the size of the generator's inputs, and whether any generator
  weight is non-finite. Then it stops the run.
- `probe.py` runs it in the registry's GADY image, the one the campaign
  built, with the environment a GADY service gets plus one epoch and the seed,
  through `docker run` on the manager. It refuses to start while a GraFlag
  task is on the manager's node, since the two would share one GPU. Output
  goes to a temporary directory on the manager, removed afterwards; the probe
  lines are kept in `private/`.

Checked locally (2026-12-10) on a stand-in generator with upstream's own
`GenFGANLoss`: with raw timestamps of about 1.4e9 as an input the stand-in's
`Tanh` saturates, every output column is constant across the batch, `DL` is 0
and the loss is infinite; with the timestamps scaled down none of that
happens. That shows the probe reads those quantities; it says nothing yet
about GADY, which is what the run in GADY's image is for.

    python3 probe.py --config CFG --dry-run          # node free? image present?
    python3 probe.py --config CFG --seeds 0 142
