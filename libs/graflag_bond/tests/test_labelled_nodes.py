"""A PyGOD detector on a partly labelled graph publishes the labelled nodes only."""
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:                                    # pragma: no cover
    torch = None

from graflag_bond import train


@unittest.skipIf(torch is None, "torch is not installed")
class Published(unittest.TestCase):
    def publish(self, y, mask=None, scores=(0.1, 0.2, 0.3, 0.4)):
        data = SimpleNamespace(y=torch.tensor(y), num_nodes=4, num_edges=0, num_features=1)
        if mask is not None:
            data.labelled_mask = torch.tensor(mask)
        writer = mock.Mock()
        model = SimpleNamespace(decision_score_=torch.tensor(scores, dtype=torch.float64))
        with mock.patch.object(train.BondDetector, "get_detector_class", return_value=dict), \
                mock.patch.object(train, "get_all_parameters", return_value={}):
            train.save_results(model, train.describe_graph(data), "/tmp", writer, "bond_dominant", "g")
        info = writer.add_metadata.call_args.kwargs["summary"]["dataset_info"]
        return writer.save_scores.call_args.kwargs, info

    def test_only_labelled_nodes_with_their_own_scores(self):
        out, info = self.publish([-1, 1, -1, 0], [False, True, False, True])
        self.assertEqual((out["scores"], out["ground_truth"], out["node_ids"]), ([0.2, 0.4], [1, 0], [1, 3]))
        self.assertEqual((info["scored_split"], info["scored_samples"], info["num_nodes"], info["num_anomalies"]),
                         ("labelled_nodes", 2, 4, 1))

    def test_a_fully_labelled_graph_is_published_as_before(self):
        out, info = self.publish([0, 2, 0, 1])
        self.assertEqual((out["scores"], out["ground_truth"], out["node_ids"]),
                         ([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], [0, 1, 2, 3]))
        self.assertEqual(info["scored_split"], "all_nodes")

    def test_a_missing_score_is_refused(self):
        with self.assertRaises(ValueError):
            self.publish([0, 1, 0, 0], scores=(0.1, 0.2, 0.3))


if __name__ == "__main__":
    unittest.main()
