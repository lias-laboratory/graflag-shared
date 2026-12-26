"""The fraud graphs: unlabelled nodes stay in the graph and are never scored."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch
    import torch_geometric  # noqa: F401
except ImportError:                                    # pragma: no cover
    torch = None

from graflag_runner import evaluated_nodes, fraud_graphs, load_attributed_graph


@unittest.skipIf(torch is None, "torch_geometric is not installed")
class FraudGraphs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def elliptic(self, classes="txId,class\n30,unknown\n10,2\n20,1\n"):
        d = self.root / "fraud_elliptic"
        d.mkdir()
        (d / "elliptic_txs_features.csv").write_text("10,1,0.5\n20,1,0.25\n30,2,-1.5\n")
        (d / "elliptic_txs_classes.csv").write_text(classes)
        (d / "elliptic_txs_edgelist.csv").write_text("txId1,txId2\n10,20\n20,10\n30,20\n")
        return d

    def test_elliptic_labels_follow_the_transaction_not_the_row(self):
        g = load_attributed_graph(self.elliptic())
        self.assertEqual(g.y.tolist(), [0, 1, -1])
        self.assertEqual(g.x.tolist(), [[1, 0.5], [1, 0.25], [2, -1.5]])
        self.assertEqual(g.edge_index.t().tolist(), [[0, 1], [1, 0], [1, 2], [2, 1]])
        ids, truth = evaluated_nodes(g)
        self.assertEqual((ids.tolist(), truth.tolist()), ([0, 1], [0, 1]))

    def test_elliptic_with_a_class_missing_is_refused(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            load_attributed_graph(self.elliptic("txId,class\n10,2\n20,1\n"))

    def test_dgraphfin_background_users_are_not_fraud(self):
        d = self.root / "fraud_dgraphfin"
        d.mkdir()
        np.savez(d / "dgraphfin.npz", x=np.zeros((5, 17)), y=np.array([2, 1, 0, 3, 0]),
                 edge_index=np.array([[0, 1], [1, 4], [2, 2]]))
        g = load_attributed_graph(d)
        self.assertEqual(g.num_nodes, 5)
        self.assertEqual(g.edge_index.size(1), 4)      # both ways, self-loop dropped
        ids, truth = evaluated_nodes(g)
        self.assertEqual((ids.tolist(), truth.tolist()), ([1, 2, 4], [1, 0, 0]))

    def test_an_edge_outside_the_graph_is_refused(self):
        with self.assertRaises(ValueError):
            fraud_graphs._undirected([0], [3], 3)


@unittest.skipIf(torch is None, "torch is not installed")
class EvaluatedNodes(unittest.TestCase):
    def test_a_fully_labelled_graph_keeps_every_node_and_every_anomaly_type(self):
        ids, truth = evaluated_nodes(SimpleNamespace(y=torch.tensor([0, 1, 2, 3])))
        self.assertEqual((ids.tolist(), truth.tolist()), ([0, 1, 2, 3], [0, 1, 1, 1]))

    def test_negative_labels_without_a_mask_are_refused(self):
        with self.assertRaises(ValueError):
            evaluated_nodes(SimpleNamespace(y=torch.tensor([0, -1])))

    def test_a_mask_that_disagrees_with_y_is_refused(self):
        for y, mask in (([0, -1], [True, True]), ([0, 1], [True, False]), ([0, 2], [True, True])):
            with self.subTest(y=y), self.assertRaises(ValueError):
                evaluated_nodes(SimpleNamespace(y=torch.tensor(y), labelled_mask=torch.tensor(mask)))


if __name__ == "__main__":
    unittest.main()
