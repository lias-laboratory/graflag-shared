"""methods/gady/epoch_rule.py: which epoch GADY publishes.

test_labels must be exactly the loop it replaced (keep the best test AP among
epochs that produced scores, stop after `patience` epochs without
improvement), and last_epoch must keep the last scored epoch and never stop,
while recording what upstream's rule would have done. Runs without torch or
the upstream clone.
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "methods" / "gady"


class EarlyStopMonitor(object):
    """Upstream GADY's utils/utils.py:53-79 at the pinned commit, verbatim in behaviour."""

    def __init__(self, max_round=3, higher_better=True, tolerance=1e-10):
        self.max_round = max_round
        self.num_round = 0
        self.epoch_count = 0
        self.best_epoch = 0
        self.last_best = None
        self.higher_better = higher_better
        self.tolerance = tolerance

    def early_stop_check(self, curr_val):
        if not self.higher_better:
            curr_val *= -1
        if self.last_best is None:
            self.last_best = curr_val
        elif (curr_val - self.last_best) / np.abs(self.last_best) > self.tolerance:
            self.last_best = curr_val
            self.num_round = 0
            self.best_epoch = self.epoch_count
        else:
            self.num_round += 1
        self.epoch_count += 1
        return self.num_round >= self.max_round


def old_loop(epochs, patience=5):
    """The loop in train_graflag.py before epoch_rule.py: (kept epochs, last epoch run, run_ap, run_auc, stopped)."""
    early_stopper = EarlyStopMonitor(max_round=patience)
    run_auc, run_ap, kept = -1.0, -1.0, []
    for epoch, (test_ap, test_auc, scored) in enumerate(epochs, 1):
        if scored and test_ap > run_ap:
            run_ap, run_auc = test_ap, test_auc
            kept.append(epoch)
        if early_stopper.early_stop_check(test_ap):
            return kept, epoch, run_ap, run_auc, True
    return kept, epoch, run_ap, run_auc, False


def drive(rule, epochs):
    kept, run = [], (-1.0, -1.0)
    for epoch, (test_ap, test_auc, scored) in enumerate(epochs, 1):
        keep, stop = rule.after_epoch(test_ap, test_auc, scored=scored)
        if keep:
            kept.append(epoch)
            run = (test_ap, test_auc)
        if stop:
            break
    return kept, epoch, run


def load():
    spec = importlib.util.spec_from_file_location("gady_epoch_rule", METHOD / "epoch_rule.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_aucs(node, prefix=""):
    # graflag verify's _collect_aucs: every number under a key containing "auc".
    found = {}
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                found.update(collect_aucs(value, path))
            elif "auc" in str(key).lower() and isinstance(value, (int, float)) and not isinstance(value, bool):
                found[path] = float(value)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found.update(collect_aucs(value, f"{prefix}[{i}]"))
    return found


# (test AP, test AUC, produced scores). Epoch 4 has the highest AP so far but
# no scores: not kept, though the monitor counts it, so epoch 5's 0.61 is kept
# (above epoch 3's 0.60) while the monitor sees no improvement, and epoch 6
# ties it (not kept: upstream keeps on a strictly higher AP); upstream stops
# at epoch 9, five epochs without improving on 0.62; epoch 11's AP beats
# everything but comes after upstream's stop.
SEQUENCE = ([(0.40, 0.90, True), (0.55, 0.95, True), (0.60, 0.96, True), (0.62, 0.97, False),
             (0.61, 0.96, True), (0.61, 0.95, True), (0.58, 0.94, True), (0.57, 0.93, True),
             (0.56, 0.92, True), (0.55, 0.91, True), (0.70, 0.98, True)]
            + [(0.50, 0.90, True)] * 39)
RANDOM = [[(a, b, bool(c)) for a, b, c in zip(*(np.random.default_rng(s).uniform(0.1, 0.9, 50) for _ in range(2)),
                                              np.random.default_rng(s + 99).uniform(0, 1, 50) > 0.1)]
          for s in range(20)]


class EpochRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load()

    def rule(self, select):
        return self.m.EpochRule(select, EarlyStopMonitor(max_round=5))

    def test_test_labels_is_the_loop_it_replaced(self):
        for epochs in [SEQUENCE] + RANDOM:
            rule = self.rule("test_labels")
            kept, last, run = drive(rule, epochs)
            old_kept, old_last, old_ap, old_auc, stopped = old_loop(epochs)
            self.assertEqual((kept, last, run), (old_kept, old_last, (old_ap, old_auc)))
            self.assertEqual(rule.label_stop_epoch, old_last if stopped else None)

    def test_sequence_as_designed(self):
        rule = self.rule("test_labels")
        kept, last, run = drive(rule, SEQUENCE)
        self.assertEqual((kept, last, run), ([1, 2, 3, 5], 9, (0.61, 0.96)))

    def test_last_epoch_publishes_the_last_epoch_and_never_stops(self):
        rule = self.rule("last_epoch")
        kept, last, run = drive(rule, SEQUENCE)
        self.assertEqual((last, kept[-1], run), (50, 50, (0.50, 0.90)))
        self.assertEqual(len(rule.ap_by_epoch), 50)

    def test_last_epoch_records_upstreams_choice_from_the_same_training(self):
        for epochs in [SEQUENCE] + RANDOM:
            label_free, published = self.rule("last_epoch"), self.rule("test_labels")
            drive(label_free, epochs)
            drive(published, epochs)
            for key in ("label_selected_epoch", "label_selected_ap", "label_selected_roc", "label_stop_epoch"):
                self.assertEqual(getattr(label_free, key), getattr(published, key), key)
        rule = self.rule("last_epoch")
        drive(rule, SEQUENCE)
        self.assertEqual((rule.label_selected_epoch, rule.label_selected_ap, rule.label_selected_roc,
                          rule.label_stop_epoch), (5, 0.61, 0.96, 9))

    def test_the_record_gives_verify_nothing_to_match(self):
        rule = self.rule("last_epoch")
        drive(rule, SEQUENCE)
        self.assertEqual(collect_aucs({"training_info": {"runs": [{"selection": rule.record()}]}}), {})

    def test_an_unknown_selection_is_refused(self):
        with self.assertRaisesRegex(ValueError, "last_epoch"):
            self.rule("best_ap")


class Wiring(unittest.TestCase):
    """What only the script and the .env can get wrong."""

    source = (METHOD / "train_graflag.py").read_text()

    def test_the_config_and_env_publish_as_upstream_does(self):
        self.assertIn("    select: str = 'test_labels'\n", self.source)
        self.assertIn("_SELECT=test_labels", (METHOD / ".env").read_text().splitlines())

    def test_select_is_checked_before_anything_runs(self):
        built = self.source.index("config = Config(**params(Config))")
        checked = self.source.index("if config.select not in SELECTIONS:")
        self.assertLess(built, checked)
        self.assertLess(checked, self.source.index("warn_about_inert_params(config)"))
        self.assertIn("if config.select == 'last_epoch' and config.n_runs != 1:", self.source)

    def test_best_names_only_where_they_describe_the_published_epoch(self):
        self.assertEqual(self.source.count('"best_auc": float('), 1)
        line = self.source.index('"best_auc": float(')
        self.assertIn("if config.select == 'test_labels' else", self.source[line:line + 200])

    def test_the_rule_decides_what_is_kept(self):
        self.assertIn("keep, stop = rule.after_epoch(test_ap, test_auc, scored=scores is not None)", self.source)
        self.assertNotIn("early_stopper.early_stop_check", self.source)


if __name__ == "__main__":
    unittest.main()
