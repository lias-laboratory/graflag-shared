"""Every one of the nine result types, written as a method writes it, then scored.

Only four of the nine types are written by a shipped method (static node,
edge stream, graph stream and temporal edge scores), so without this test the
other five rest on their definition alone. Each case goes through the two
pieces a real run uses: graflag_runner's ResultWriter writes results.json, and
graflag_evaluator's Evaluator scores it.

Every case holds the same six scored entities, in the shape RESULTS_STANDARD.md
gives the type: a flat list for a static type, one row per step for a temporal
type, a sequence with timestamps for a stream. The positives score 0.9 and 0.4
and the negatives 0.8, 0.3, 0.2 and 0.1, so 7 of the 8 positive-negative pairs
are ordered correctly and the AUC-ROC is 7/8 = 0.875, worked out by hand.

Each case also holds reserved values: a -1 (a score the method could not
assign) in every type and a -2 (an entity absent at that step) in the temporal
ones. Both are labelled anomalous, so keeping either puts a positive below
every negative. Declared through save_scores(markers=...), they are dropped and
the AUC is 0.875; undeclared, they are scores like any other, and with m of
them the AUC is 7 of 4 x (2 + m) pairs.
"""

import json
import tempfile
import unittest
from pathlib import Path

from graflag_runner import ResultWriter
from graflag_evaluator.evaluator import Evaluator

AUC = 0.875  # 7 of 8 pairs, see the module docstring
SCORES = [0.9, 0.8, 0.4, 0.3, 0.2, 0.1]
LABELS = [1, 0, 1, 0, 0, 0]
EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [0, 2]]

# result type -> (scores, ground_truth, extra fields, entries that are -2)
CASES = {
    "NODE_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1], {"node_ids": list(range(7))}, 0),
    "EDGE_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1], {"edges": EDGES}, 0),
    "GRAPH_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1], {"graph_ids": list(range(7))}, 0),
    # one row per step, the same entities in every row; -2 where one is absent
    "TEMPORAL_NODE_ANOMALY_SCORES": (
        [[0.9, 0.8, 0.4, -2], [0.3, 0.2, 0.1, -1]],
        [[1, 0, 1, 1], [0, 0, 0, 1]],
        {"timestamps": [0, 1], "node_ids": [0, 1, 2, 3]}, 1),
    # rows of different lengths: each step has its own edges
    "TEMPORAL_EDGE_ANOMALY_SCORES": (
        [[0.9, 0.8, -2], [0.4, 0.3, 0.2, 0.1, -1]],
        [[1, 0, 1], [1, 0, 0, 0, 1]],
        {"timestamps": [0, 1]}, 1),
    "TEMPORAL_GRAPH_ANOMALY_SCORES": (
        [[0.9, 0.8, 0.4], [0.3, 0.2, 0.1], [-2, -1, -2]],
        [[1, 0, 1], [0, 0, 0], [1, 1, 1]],
        {"timestamps": [0, 1, 2], "graph_ids": [0, 1, 2]}, 2),
    # a sequence in arrival order, one timestamp per score
    "NODE_STREAM_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1],
        {"timestamps": list(range(7)), "node_ids": [0, 1, 2, 0, 1, 2, 0]}, 0),
    "EDGE_STREAM_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1],
        {"timestamps": list(range(7)), "edges": EDGES}, 0),
    "GRAPH_STREAM_ANOMALY_SCORES": (
        SCORES + [-1], LABELS + [1],
        {"timestamps": list(range(7)), "graph_ids": [0, 1, 0, 1, 0, 1, 0]}, 0),
}


class EveryResultTypeIsScored(unittest.TestCase):

    def test_the_cases_cover_the_nine_types(self):
        self.assertEqual(set(CASES), set(ResultWriter.VALID_RESULT_TYPES))
        self.assertEqual(len(CASES), 9)

    def test_written_then_evaluated(self):
        for result_type, (scores, labels, extra, inactive) in CASES.items():
            with self.subTest(result_type=result_type), tempfile.TemporaryDirectory() as tmp:
                writer = ResultWriter(output_dir=tmp)
                writer.save_scores(result_type=result_type, scores=scores,
                                   ground_truth=labels, markers=[-1, -2], **extra)
                writer.add_metadata(method_name="nine-types-test")
                writer.finalize()

                published = json.loads((Path(tmp) / "results.json").read_text())
                self.assertEqual(published["result_type"], result_type)
                self.assertEqual(published["scores"], scores)
                self.assertEqual(published["markers"], [-2, -1])

                evaluator = Evaluator(Path(tmp))
                evaluation = json.loads(evaluator.evaluate().read_text())
                self.assertEqual(evaluation["result_type"], result_type)
                self.assertNotIn("errors", evaluation)
                metrics = evaluation["metrics"]
                self.assertAlmostEqual(metrics["auc_roc"], AUC, places=12)
                self.assertEqual(metrics["filtering"]["kept"], 6)
                self.assertEqual(metrics["filtering"]["dropped_unknown"], 1)
                self.assertEqual(metrics["filtering"]["dropped_inactive"], inactive)
                self.assertEqual(metrics["filtering"]["kept_marker_values"], 0)

    def test_undeclared_reserved_values_are_scored(self):
        for result_type, (scores, labels, extra, inactive) in CASES.items():
            with self.subTest(result_type=result_type), tempfile.TemporaryDirectory() as tmp:
                writer = ResultWriter(output_dir=tmp)
                writer.save_scores(result_type=result_type, scores=scores,
                                   ground_truth=labels, **extra)
                writer.finalize()
                self.assertNotIn("markers", json.loads((Path(tmp) / "results.json").read_text()))

                metrics = json.loads(Evaluator(Path(tmp)).evaluate().read_text())["metrics"]
                m = 1 + inactive  # the -1 and any -2, all labelled anomalous
                self.assertEqual(metrics["filtering"]["kept"], 6 + m)
                self.assertEqual(metrics["filtering"]["kept_marker_values"], m)
                self.assertEqual(metrics["filtering"]["dropped_unknown"], 0)
                self.assertAlmostEqual(metrics["auc_roc"], round(7 / (4 * (2 + m)), 4), places=12)

    def test_an_invalid_declaration_stops_the_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "results.json").write_text(json.dumps({
                "result_type": "NODE_ANOMALY_SCORES", "scores": [0.9, 0.1],
                "ground_truth": [1, 0], "markers": [0], "metadata": {}}))
            with self.assertRaises(ValueError):
                Evaluator(Path(tmp))


if __name__ == "__main__":
    unittest.main()
