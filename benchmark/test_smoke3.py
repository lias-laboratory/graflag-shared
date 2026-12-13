"""The DyGLib and NetWalk smoke stage (snapshot_track/make_jobs.py, smoke-3).

    cd graflag-shared/benchmark && python3 -m unittest test_smoke3 -v
"""
import importlib.util
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("make_jobs", HERE / "snapshot_track" / "make_jobs.py")
jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jobs)


def env(method):
    """A method's .env as a dict, the way graflag reads it (no inline comments in these files)."""
    out = {}
    for line in (ROOT / "methods" / method / ".env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key] = value
    return out


class Smoke3(unittest.TestCase):
    def setUp(self):
        self.jobs = jobs.smoke3_jobs()

    def test_the_gates_come_first_then_the_timings(self):
        gates, timings = self.jobs[:9], self.jobs[9:]
        self.assertEqual(len(self.jobs), 26)
        self.assertEqual({j["dataset"] for j in gates}, {"snap_uci_inj10"})
        self.assertEqual([j["method"] for j in gates], list(jobs.DYGLIB) + ["netwalk"])
        dyglib = [(j["method"], j["dataset"]) for j in timings if j["method"] != "netwalk"]
        self.assertEqual(sorted(dyglib), sorted((m, d) for m in jobs.DYGLIB
                                                for d in ("snap_reddit", "snap_digg_inj10")))
        self.assertEqual([(j["method"], j["dataset"]) for j in timings if j["method"] == "netwalk"],
                         [("netwalk", "snap_digg_inj10")])
        # A gate runs at the defaults; only a timing run is cut to two epochs.
        self.assertFalse(any("NUM_EPOCHS" in j["params"] for j in gates))
        self.assertTrue(all(j["params"]["NUM_EPOCHS"] == 2 for j in timings if j["method"] != "netwalk"))

    def test_every_dyglib_run_has_the_campaign_budget(self):
        for j in self.jobs:
            with self.subTest(method=j["method"], dataset=j["dataset"]):
                if j["method"] == "netwalk":
                    self.assertNotIn("TIME_BUDGET_S", j["params"])
                    self.assertFalse(j["gpu"])
                else:
                    self.assertEqual(j["params"]["TIME_BUDGET_S"], 4 * 3600 - 15 * 60)
                    self.assertTrue(j["gpu"])

    def test_every_run_is_alone_at_seed_0(self):
        for j in self.jobs:
            self.assertEqual((j["params"]["SEED"], j["label"], j["exclusive"], j["build"]),
                             (0, "track-smoke", True, True))

    def test_every_parameter_is_one_the_method_declares(self):
        # params() drops a key its Config does not take, so a misspelt one would
        # leave the run at its default and say nothing.
        for j in self.jobs:
            declared = {k[1:] for k in env(j["method"]) if k.startswith("_")}
            with self.subTest(method=j["method"]):
                self.assertLessEqual(set(j["params"]), declared)

    def test_the_eight_methods_are_the_dyglib_directories_and_share_one_image(self):
        dirs = sorted(p.name for p in (ROOT / "methods").glob("dyglib_*"))
        self.assertEqual(sorted(jobs.DYGLIB), dirs)
        for m in jobs.DYGLIB:
            self.assertEqual((env(m)["METHOD_NAME"], env(m)["IMAGE"]), (m, "dyglib"))
        self.assertTrue((ROOT / "images" / "dyglib" / "Dockerfile").is_file())
        self.assertNotIn("IMAGE", env("netwalk"))

    def test_the_organic_counts_are_the_track_documents(self):
        doc = (ROOT / "datasets" / "SNAPSHOT_TRACK.md").read_text()
        for name, (test, labelled) in jobs.ORGANIC_TEST.items():
            row = re.search(rf"^\| `{name}` \|.*$", doc, re.M)
            self.assertIsNotNone(row, name)
            cells = [c.strip() for c in row.group(0).strip("|").split("|")]
            self.assertEqual(int(cells[4].replace(",", "")), test, name)
            self.assertEqual(int(cells[5].split()[0].replace(",", "")), labelled, name)
        self.assertFalse(set(jobs.ORGANIC_TEST) & set(jobs.TEST_EDGES))


if __name__ == "__main__":
    unittest.main()
