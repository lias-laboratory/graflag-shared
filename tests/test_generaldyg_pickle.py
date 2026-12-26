"""methods/generaldyg/pickle_cache.py: the preprocessing cache, against a fake generator.

Upstream's generate_datasets.py takes hours; these tests stand a short script in
for it, which writes <data_set>.pkl in its working directory as upstream does.
No torch and no upstream checkout needed.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "methods" / "generaldyg"

try:
    import graflag_runner  # noqa: F401
    SKIP = None
except ImportError as e:
    SKIP = f"needs graflag_runner: {e}"

FAKE_GENERATOR = """\
import argparse, random
ap = argparse.ArgumentParser()
ap.add_argument("--dir_data"); ap.add_argument("--data_set"); ap.add_argument("--neg")
a = ap.parse_args()
if a.data_set != "writes_nothing":
    open(a.data_set + ".pkl", "w").write(repr(random.random()))
"""


def load():
    spec = importlib.util.spec_from_file_location("pickle_cache", METHOD / "pickle_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(SKIP, SKIP)
class PickleCache(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = self.tmp / "data"
        self.data.mkdir()
        self.gen = self.tmp / "generate_datasets.py"
        self.gen.write_text(FAKE_GENERATOR)
        self.pc = load()

    def config(self, name="g", seed=0):
        (self.data / f"{name}_0.5_0.1.csv").write_text("id,u,i,label\n")
        return SimpleNamespace(data_set=name, neg=1, seed=seed)

    def build(self, config):
        return self.pc.build_pickle(self.data, config, self.gen)

    def test_a_scratch_directory_left_by_a_stopped_build_does_not_stop_the_next(self):
        # Campaign 2b: a run stopped mid-build left .build-<pid>, and a later run
        # on another container with the same pid failed before it began.
        config = self.config()
        cache = self.data / ".generaldyg" / "g-neg1-seed0"
        cache.mkdir(parents=True)
        (cache / f".build-{os.getpid()}").mkdir()
        cache_dir, built_s, charged = self.build(config)
        self.assertTrue((cache_dir / "g.pkl").is_file())
        self.assertTrue((cache_dir / self.pc.BUILD_RECORD).is_file())

    def test_a_built_pickle_is_reused_with_its_recorded_time(self):
        config = self.config()
        _, built_s, _ = self.build(config)
        first = (self.data / ".generaldyg" / "g-neg1-seed0" / "g.pkl").read_text()
        _, again_s, charged = self.build(config)
        self.assertEqual(again_s, 0.0)
        self.assertAlmostEqual(charged, built_s)
        self.assertEqual((self.data / ".generaldyg" / "g-neg1-seed0" / "g.pkl").read_text(), first)

    def test_the_seed_reaches_the_generator(self):
        a = self.build(self.config("g", seed=0))[0] / "g.pkl"
        b = self.build(self.config("g", seed=1))[0] / "g.pkl"
        c = self.pc.build_pickle(self.data, self.config("g", seed=0), self.gen,
                                 cache_root=self.tmp / "other")[0] / "g.pkl"
        self.assertNotEqual(a.read_text(), b.read_text())
        self.assertEqual(a.read_text(), c.read_text())

    def test_a_generator_that_writes_nothing_raises_and_leaves_no_pickle(self):
        config = self.config("writes_nothing")
        with self.assertRaises(RuntimeError):
            self.build(config)
        cache = self.data / ".generaldyg" / "writes_nothing-neg1-seed0"
        self.assertEqual(list(cache.iterdir()), [], "a failed build leaves its scratch behind")


if __name__ == "__main__":
    unittest.main()
