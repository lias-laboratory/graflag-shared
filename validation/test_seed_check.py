"""seed_check.py: inert seeds and same-seed variation, with no cluster.

    cd graflag-shared/validation && python3 -m unittest test_seed_check -v

The probe is run by a real interpreter against a fixture share, as on the
manager, so the hashes these tests compare are the ones the check computes.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_check  # noqa: E402


def row(exp, seed, method="m", dataset="d", label="phase-a", status="completed", gpu=False,
        **params):
    return {"experiment": exp, "method": method, "dataset": dataset, "label": label,
            "status": status, "gpu": gpu, "params": dict(params, SEED=seed)}


class Probe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.shared = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, scores):
        d = self.shared / "experiments" / name
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps({"scores": scores, "metadata": {"x": name}}))

    def probe(self, names):
        done = subprocess.run([sys.executable, "-c", seed_check.PROBE, str(self.shared),
                               json.dumps(names)], capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_same_scores_hash_alike_whatever_the_metadata(self):
        self.write("a", [0.1, 0.2, 3])
        self.write("b", [0.1, 0.2, 3.0])          # int and float of one value
        self.write("c", [0.1, 0.2, 3.0000001])
        h = self.probe(["a", "b", "c"])
        self.assertEqual(h["a"]["sha256"], h["b"]["sha256"])
        self.assertNotEqual(h["a"]["sha256"], h["c"]["sha256"])
        self.assertEqual(h["a"]["n"], 3)

    def test_nested_scores_are_flattened_and_order_counts(self):
        self.write("snap", [[0.1, 0.2], [0.3]])
        self.write("flat", [0.1, 0.2, 0.3])
        self.write("swapped", [0.2, 0.1, 0.3])
        h = self.probe(["snap", "flat", "swapped"])
        self.assertEqual(h["snap"]["sha256"], h["flat"]["sha256"])
        self.assertNotEqual(h["flat"]["sha256"], h["swapped"]["sha256"])

    def test_a_missing_result_is_reported_not_hashed(self):
        h = self.probe(["gone"])
        self.assertIn("error", h["gone"])
        self.assertNotIn("sha256", h["gone"])


class Classify(unittest.TestCase):
    def test_five_seeds_one_vector_is_inert(self):
        rows = [row(f"e{s}", s, ALGORITHM="anograph") for s in range(5)]
        rep = seed_check.classify(rows, {f"e{s}": {"sha256": "x", "n": 3} for s in range(5)})
        self.assertEqual(len(rep["inert"]), 1)
        self.assertEqual(rep["inert"][0]["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(rep["seeds_differ"], 0)

    def test_seeds_with_different_vectors_are_not_inert(self):
        rows = [row(f"e{s}", s) for s in range(5)]
        rep = seed_check.classify(rows, {f"e{s}": {"sha256": f"h{s}"} for s in range(5)})
        self.assertEqual(rep["inert"], [])
        self.assertEqual(rep["seeds_differ"], 1)

    def test_one_seed_twice_is_not_inert_but_can_differ(self):
        # Two runs at one seed agreeing says nothing about the seed reaching
        # the method; two runs at one seed disagreeing is the F-FADE defect.
        same = seed_check.classify([row("a", 0), row("b", 0)], {"a": {"sha256": "x"}, "b": {"sha256": "x"}})
        self.assertEqual(same["inert"], [])
        self.assertEqual(same["same_seed_differs"], [])
        diff = seed_check.classify([row("a", 0), row("b", 0, label="a2-alone")],
                                   {"a": {"sha256": "x"}, "b": {"sha256": "y"}})
        self.assertEqual(diff["same_seed_differs"][0]["vectors_per_seed"], {"0": 2})
        self.assertEqual(diff["same_seed_differs"][0]["labels"], ["a2-alone", "phase-a"])

    def test_every_repeated_seed_is_listed_with_its_runs_and_vectors(self):
        # The repeat tables read "one vector" from here; a seed whose runs
        # agree must be listed too, and a seed run once must not be.
        rows = [row("a", 0), row("b", 0), row("c", 0), row("d", 1), row("e", 2), row("f", 2)]
        hashes = {"a": {"sha256": "x"}, "b": {"sha256": "x"}, "c": {"sha256": "x"},
                  "d": {"sha256": "y"}, "e": {"sha256": "z"}, "f": {"sha256": "w"}}
        (g,) = seed_check.classify(rows, hashes)["repeated_seeds"]
        self.assertEqual(g["runs_per_seed"], {"0": 3, "2": 2})
        self.assertEqual(g["vectors_per_seed"], {"0": 1, "2": 2})
        once = seed_check.classify([row("a", 0), row("b", 1)], {"a": {"sha256": "x"}, "b": {"sha256": "y"}})
        self.assertEqual(once["repeated_seeds"], [])

    def test_two_seeds_with_one_vector_in_a_varying_group_coincide(self):
        rows = [row(f"e{s}", s, ALGORITHM="anoedgel") for s in range(5)]
        digests = {"e0": "a", "e1": "b", "e2": "b", "e3": "c", "e4": "d"}
        rep = seed_check.classify(rows, {e: {"sha256": d} for e, d in digests.items()})
        self.assertEqual(rep["inert"], [])
        self.assertEqual(rep["seeds_differ"], 1)
        self.assertEqual(rep["seeds_coincide"][0]["same_scores"], [[1, 2]])

    def test_an_inert_group_is_not_also_reported_as_coinciding(self):
        rows = [row(f"e{s}", s) for s in range(3)]
        rep = seed_check.classify(rows, {f"e{s}": {"sha256": "x"} for s in range(3)})
        self.assertEqual(len(rep["inert"]), 1)
        self.assertEqual(rep["seeds_coincide"], [])

    def test_a_repeat_of_one_seed_is_not_a_coincidence(self):
        rows = [row("a", 0), row("b", 0, label="seeds-repeat"), row("c", 1)]
        rep = seed_check.classify(rows, {"a": {"sha256": "x"}, "b": {"sha256": "x"},
                                         "c": {"sha256": "y"}})
        self.assertEqual(rep["seeds_coincide"], [])

    def test_parameters_other_than_the_seed_separate_groups(self):
        rows = [row("a", 0, ALGORITHM="x"), row("b", 1, ALGORITHM="y")]
        rep = seed_check.classify(rows, {"a": {"sha256": "h"}, "b": {"sha256": "h"}})
        self.assertEqual(rep["inert"], [])
        self.assertEqual(rep["groups"], 2)
        self.assertEqual(rep["single_run"], 2)

    def test_runs_that_did_not_complete_or_could_not_be_read_are_left_out(self):
        rows = [row("a", 0), row("b", 1, status="failed"), row("c", 2)]
        rep = seed_check.classify(rows, {"a": {"sha256": "h"}, "b": {"sha256": "h"},
                                         "c": {"error": "FileNotFoundError"}})
        self.assertEqual(rep["inert"], [])
        self.assertEqual(rep["single_run"], 1)


if __name__ == "__main__":
    unittest.main()
