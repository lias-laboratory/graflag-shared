"""methods/generaldyg/epoch_rule.py: which epoch GeneralDyG publishes.

test_labels must be exactly the loop it replaced (upstream's: keep the best
test AUC, stop after ten epochs without improvement), and last_epoch must
neither keep nor stop while recording what upstream's rule would have done.
Runs without torch or the upstream clone.
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "methods" / "generaldyg"


class EarlyStopMonitor:
    """Upstream's utils.py:6-30 at the pinned commit, verbatim in behaviour."""

    def __init__(self, max_round=10, higher_better=True, tolerance=1e-3):
        self.max_round = max_round
        self.num_round = 0
        self.epoch_count = 0
        self.best_epoch = 0
        self.last_best = None
        self.higher_better = higher_better
        self.tolerance = tolerance

    def early_stop_check(self, curr_val):
        self.epoch_count += 1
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
        return self.num_round >= self.max_round


def old_loop(aucs):
    """The loop in train_graflag.py before epoch_rule.py: (kept epochs, last epoch run)."""
    max_test_auc, kept, stopper = 0.0, [], EarlyStopMonitor(higher_better=True)
    for epoch, test_auc in enumerate(aucs, 1):
        if test_auc > max_test_auc:
            max_test_auc = test_auc
            kept.append(epoch)
        if stopper.early_stop_check(test_auc):
            break
    return kept, epoch, max_test_auc


def drive(rule, aucs):
    kept = []
    for epoch, test_auc in enumerate(aucs, 1):
        keep, stop = rule.after_epoch(test_auc)
        if keep:
            kept.append(epoch)
        if stop:
            break
    return kept, epoch


def load():
    spec = importlib.util.spec_from_file_location("generaldyg_epoch_rule", METHOD / "epoch_rule.py")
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


# Best at epoch 2, a tie at 4 (not an improvement under '>'), small gains
# under the monitor's 0.1% tolerance, so upstream stops at epoch 12; then a
# higher AUC at 15 that upstream never reaches.
SEQUENCE = [0.70, 0.78, 0.77, 0.78, 0.7805, 0.7801, 0.76, 0.75, 0.74, 0.73, 0.72, 0.71,
            0.70, 0.79, 0.81] + [0.65] * 185
RANDOM = [list(np.random.default_rng(s).uniform(0.4, 0.9, 200)) for s in range(20)]


class EpochRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load()

    def rule(self, select):
        return self.m.EpochRule(select, EarlyStopMonitor(higher_better=True))

    def test_test_labels_is_the_loop_it_replaced(self):
        for aucs in [SEQUENCE] + RANDOM:
            rule = self.rule("test_labels")
            kept, last = drive(rule, aucs)
            old_kept, old_last, old_best = old_loop(aucs)
            self.assertEqual((kept, last), (old_kept, old_last))
            self.assertEqual(rule.label_selected_epoch, old_kept[-1])
            self.assertEqual(rule.label_selected_roc, old_best)
            self.assertEqual(rule.label_stop_epoch, old_last)

    def test_sequence_as_designed(self):
        kept, last = drive(self.rule("test_labels"), SEQUENCE)
        self.assertEqual((kept, last), ([1, 2, 5], 12))

    def test_last_epoch_trains_everything_and_keeps_nothing(self):
        rule = self.rule("last_epoch")
        kept, last = drive(rule, SEQUENCE)
        self.assertEqual((kept, last), ([], 200))
        self.assertEqual(rule.roc_by_epoch, SEQUENCE)

    def test_last_epoch_records_upstreams_choice_from_the_same_training(self):
        for aucs in [SEQUENCE] + RANDOM:
            label_free, published = self.rule("last_epoch"), self.rule("test_labels")
            drive(label_free, aucs)
            drive(published, aucs)
            for key in ("label_selected_epoch", "label_selected_roc", "label_stop_epoch"):
                self.assertEqual(getattr(label_free, key), getattr(published, key), key)
        rule = self.rule("last_epoch")
        drive(rule, SEQUENCE)
        # 0.81 at epoch 15 comes after upstream's stop: not upstream's choice.
        self.assertEqual((rule.label_selected_epoch, rule.label_selected_roc, rule.label_stop_epoch),
                         (5, 0.7805, 12))

    def test_the_record_gives_verify_nothing_to_match(self):
        rule = self.rule("last_epoch")
        drive(rule, SEQUENCE)
        record = rule.record()
        self.assertEqual(record["select"], "last_epoch")
        self.assertEqual(collect_aucs({"training_info": record}), {})

    def test_an_unknown_selection_is_refused(self):
        with self.assertRaisesRegex(ValueError, "last_epoch"):
            self.rule("best_epoch")


class Wiring(unittest.TestCase):
    """What only the script and the .env can get wrong."""

    def test_select_has_a_default_before_apply_params(self):
        # apply_params() writes only names the namespace already has, and
        # drops the rest with a warning: without the default first, _SELECT
        # would be ignored and every run would be the as-published one.
        source = (METHOD / "train_graflag.py").read_text()
        default = source.index('config.select = "test_labels"')
        self.assertLess(default, source.index("apply_params(config"))
        self.assertLess(source.index("apply_params(config"), source.index("if config.select not in SELECTIONS"))

    def test_the_env_publishes_as_upstream_does(self):
        env = (METHOD / ".env").read_text().splitlines()
        self.assertIn("_SELECT=test_labels", env)

    def test_best_test_auc_only_where_it_is_the_published_number(self):
        source = (METHOD / "train_graflag.py").read_text()
        self.assertEqual(source.count('"best_test_auc"'), 1)
        line = source.index('"best_test_auc"')
        self.assertIn('if config.select == "test_labels" else {}', source[line:line + 200])


if __name__ == "__main__":
    unittest.main()
