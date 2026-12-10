"""Which epoch's scores GeneralDyG publishes, and when its training stops.

Upstream (train.py:142-189) evaluates the test split after every epoch, keeps
the weights of the epoch with the highest test AUC, and stops once its
EarlyStopMonitor has seen ten epochs without improving on it. Both the
published checkpoint and the length of training are chosen with the test
labels. `_SELECT` picks between that rule and one that reads no label:

  test_labels  upstream's rule, as published.
  last_epoch   upstream's n_epochs (200), or as many as fit in the run's
               time budget (TimeBudget, _TIME_BUDGET_S), with no early
               stopping, and the last epoch's weights are published. Fixed on
               2026-12-06, the budget added on 2026-12-10, both before any
               campaign run with it (benchmark/PROTOCOL.md, "Methods that
               select on test labels").

Either way upstream's rule is replayed over the epochs that ran, so a
last_epoch run also records the epoch upstream would have published and its
AUC, measured on the same training. Those keys avoid the substring "auc":
`graflag verify` accepts a run when any `*auc*` number in the summary matches
the published scores, and the label-selected value must not be one a wrong
score vector could be matched against.

Kept apart from train_graflag.py so it can be tested without torch or the
upstream clone.
"""

import time

SELECTIONS = ("test_labels", "last_epoch")


class EpochRule:
    """Fed each epoch's test AUC; says whether to keep those weights and whether to stop.

    `monitor` is upstream's EarlyStopMonitor(higher_better=True). In
    test_labels mode this does exactly what the loop did before it: snapshot
    on a strictly higher AUC than the best so far (starting from 0.0, as
    upstream's max_test_auc does), then stop when the monitor says so. In
    last_epoch mode it never keeps or stops, and only records.
    """

    def __init__(self, select, monitor):
        if select not in SELECTIONS:
            raise ValueError(f"_SELECT must be one of {', '.join(SELECTIONS)}, got {select!r}")
        self.select = select
        self.monitor = monitor
        self.roc_by_epoch = []
        self.label_selected_roc = 0.0     # upstream's max_test_auc
        self.label_selected_epoch = None  # the epoch whose weights upstream publishes
        self.label_stop_epoch = None      # the epoch upstream's early stopping ends at

    def after_epoch(self, test_auc):
        """Record one epoch's test AUC; return (keep_these_weights, stop_now)."""
        test_auc = float(test_auc)
        self.roc_by_epoch.append(test_auc)
        epoch = len(self.roc_by_epoch)
        improved = False
        if self.label_stop_epoch is None:      # upstream has not stopped yet
            if test_auc > self.label_selected_roc:
                self.label_selected_roc, self.label_selected_epoch = test_auc, epoch
                improved = True
            if self.monitor.early_stop_check(test_auc):
                self.label_stop_epoch = epoch
        if self.select == "test_labels":
            return improved, self.label_stop_epoch is not None
        return False, False

    def record(self):
        """The summary's account of the selection; no key contains "auc"."""
        return {
            "select": self.select,
            "label_selected_epoch": self.label_selected_epoch,
            "label_selected_roc": self.label_selected_roc,
            "label_stop_epoch": self.label_stop_epoch,
            "roc_by_epoch": list(self.roc_by_epoch),
        }


class TimeBudget:
    """Whether another epoch fits in the run's time budget; label-free runs only.

    The benchmark gives a run 4 h of running time, preprocessing included
    (benchmark/PROTOCOL.md). Under _SELECT=last_epoch a run trains the
    configured epochs or as many as fit, whichever is fewer, and publishes the
    last epoch it completed. Another epoch fits when the time since the script
    started, plus the longest epoch so far and a quarter more, stays within
    `budget_s`; the job sets `budget_s` below its timeout by enough to score
    and write the results. It reads no label. A budget of 0 is none.

    Added on 2026-12-10, before any campaign run with last_epoch, when check
    runs measured 131 to 136 s per GeneralDyG epoch on snap_btc_alpha_inj10
    (200 epochs: about 7.4 h) and 5.5 min per GADY epoch on gady_email_dnc
    (50 epochs: about 4.6 h).
    """

    FACTOR = 1.25

    def __init__(self, budget_s, started, clock=time.monotonic):
        budget_s = float(budget_s)
        if budget_s < 0:
            raise ValueError(f"_TIME_BUDGET_S must be 0 (none) or positive, got {budget_s}")
        self.budget_s, self.started, self.clock = budget_s, started, clock
        self.epoch_s = []
        self._mark = None

    def start_epoch(self):
        self._mark = self.clock()

    def end_epoch(self):
        if self._mark is None:
            raise RuntimeError("end_epoch() before start_epoch()")
        self.epoch_s.append(self.clock() - self._mark)
        self._mark = None

    def room_for_another(self):
        if not self.budget_s:
            return True
        if not self.epoch_s:
            raise RuntimeError("room_for_another() before any epoch ended")
        return (self.clock() - self.started) + self.FACTOR * max(self.epoch_s) <= self.budget_s

    def record(self):
        return {"time_budget_s": self.budget_s, "epoch_s": [round(s, 1) for s in self.epoch_s]}
