"""epoch_rule.TimeBudget in methods/generaldyg and methods/gady: when a label-free run stops.

Under _SELECT=last_epoch a run trains its configured epochs or as many as fit
in _TIME_BUDGET_S, whichever is fewer. These tests drive the class with a fake
clock, so the stopping epoch is exact, and check that each script starts the
clock at import, times every epoch, consults the budget only between epochs
and only under last_epoch, and refuses a budget anywhere else. Runs without
torch or the upstream clones.
"""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("generaldyg", "gady")


def load(method):
    spec = importlib.util.spec_from_file_location(f"{method}_epoch_rule", ROOT / "methods" / method / "epoch_rule.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def drive(budget, clock, epoch_s, n_epochs):
    """The scripts' loop with a fake clock: how many epochs ran, and when the last ended."""
    for epoch in range(n_epochs):
        budget.start_epoch()
        clock.t += epoch_s[epoch % len(epoch_s)]
        budget.end_epoch()
        if epoch + 1 < n_epochs and not budget.room_for_another():
            break
    return epoch + 1, clock.t


class TimeBudgetTest(unittest.TestCase):
    def each(self):
        return [(m, load(m).TimeBudget) for m in METHODS]

    def test_no_budget_never_stops(self):
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock()
                self.assertEqual(drive(TimeBudget(0, 0.0, clock), clock, [1e6], 50)[0], 50)

    def test_it_stops_before_the_epoch_that_would_not_fit(self):
        # 50 s before the loop, 100 s epochs, a 1000 s budget: epoch 9 ends at
        # 950 s, and 950 + 1.25 x 100 > 1000, so nine epochs run.
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock(50.0)
                ran, ended = drive(TimeBudget(1000, 0.0, clock), clock, [100.0], 200)
                self.assertEqual((ran, ended), (9, 950.0))

    def test_the_boundary_is_inclusive(self):
        # Epoch 7 ends at 875 s: 875 + 125 = 1000 fits exactly, epoch 8 ends at 975.
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock(175.0)
                self.assertEqual(drive(TimeBudget(1000, 0.0, clock), clock, [100.0], 200)[0], 8)

    def test_the_longest_epoch_counts_not_the_last(self):
        # A 300 s epoch then 100 s ones: room needs 375 s, not 125 s, so epoch
        # 5 (ending at 700 s) is the last; the last epoch's length would allow 7.
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock()
                ran, ended = drive(TimeBudget(1000, 0.0, clock), clock, [300.0] + [100.0] * 199, 200)
                self.assertEqual((ran, ended), (5, 700.0))

    def test_time_before_the_first_epoch_counts(self):
        # Two hours of preparation leave room for fewer epochs: with 600 s
        # epochs and 13,500 s, the last starts by 12,750 - 600 s.
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                early, late = Clock(0.0), Clock(7200.0)
                fresh = drive(TimeBudget(13500, 0.0, early), early, [600.0], 200)[0]
                prepared = drive(TimeBudget(13500, 0.0, late), late, [600.0], 200)[0]
                self.assertEqual((fresh, prepared), (22, 10))

    def test_the_configured_epochs_still_bound_it(self):
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock()
                self.assertEqual(drive(TimeBudget(1e9, 0.0, clock), clock, [100.0], 50)[0], 50)

    def test_misuse_is_refused(self):
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "_TIME_BUDGET_S"):
                    TimeBudget(-1, 0.0)
                with self.assertRaises(RuntimeError):
                    TimeBudget(100, 0.0).end_epoch()
                with self.assertRaises(RuntimeError):
                    TimeBudget(100, 0.0).room_for_another()

    def test_the_record_has_no_auc_key(self):
        for method, TimeBudget in self.each():
            with self.subTest(method=method):
                clock = Clock()
                budget = TimeBudget(1000, 0.0, clock)
                drive(budget, clock, [100.0], 3)
                record = budget.record()
                self.assertEqual(record, {"time_budget_s": 1000.0, "epoch_s": [100.0, 100.0, 100.0]})
                self.assertFalse(any("auc" in k for k in record))


class Wiring(unittest.TestCase):
    """What only the scripts and the .env files can get wrong."""

    def source(self, method):
        return (ROOT / "methods" / method / "train_graflag.py").read_text()

    def test_declared_and_off_by_default(self):
        for method in METHODS:
            with self.subTest(method=method):
                self.assertIn("_TIME_BUDGET_S=0", (ROOT / "methods" / method / ".env").read_text().splitlines())

    def test_the_clock_starts_at_import(self):
        for method in METHODS:
            with self.subTest(method=method):
                s = self.source(method)
                self.assertIn("\nSTARTED = time.monotonic()\n", s)
                self.assertLess(s.index("\nSTARTED = time.monotonic()\n"), s.index("\ndef "))

    def test_a_budget_outside_last_epoch_is_refused(self):
        for method in METHODS:
            with self.subTest(method=method):
                s = self.source(method)
                refusal = s.index("_TIME_BUDGET_S applies to _SELECT=last_epoch only")
                self.assertIn("time_budget_s and config.select != ", s[refusal - 200:refusal])

    def test_every_epoch_is_timed_and_the_budget_read_between_epochs(self):
        for method, n in (("generaldyg", "config.n_epochs"), ("gady", "args.n_epoch")):
            with self.subTest(method=method):
                s = self.source(method)
                loop = s.index(f"for epoch in range({n}):")
                self.assertEqual(s[loop:].split("\n")[1].strip(), "budget.start_epoch()")
                end = s.index("budget.end_epoch()", loop)
                self.assertLess(end, s.index("if stop:", loop))
                self.assertIn(f"if epoch + 1 < {n} and not budget.room_for_another():", s[end:])
                self.assertIn("stopped_by", s[end:])

    def test_a_reused_pickle_is_charged(self):
        s = self.source("generaldyg")
        cache = (ROOT / "methods" / "generaldyg" / "pickle_cache.py").read_text()
        # The record is in place before the pickle, and read back on reuse.
        build = cache.index("def build_pickle(")
        self.assertLess(cache.index("os.replace(written, record)", build),
                        cache.index("os.replace(built, target)", build))
        self.assertIn('return cache, 0.0, recorded', cache)
        # A budgeted run refuses a pickle without one, and charges the one it has.
        self.assertIn("if pickle_charged_s is None and config.time_budget_s:", s)
        self.assertIn("budget = TimeBudget(config.time_budget_s, STARTED - (pickle_charged_s or 0.0))", s)
        self.assertLess(s.index("if pickle_charged_s is None and config.time_budget_s:"),
                        s.index("budget = TimeBudget(config.time_budget_s, STARTED - "))


if __name__ == "__main__":
    unittest.main()
