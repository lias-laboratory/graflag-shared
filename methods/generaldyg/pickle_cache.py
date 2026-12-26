"""GeneralDyG's preprocessing cache: upstream's generate_datasets.py, run once per input and seed.

Kept out of train_graflag.py so that it can be tested without torch or the
upstream checkout (tests/test_generaldyg_pickle.py).
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from graflag_runner import info


# Runs upstream's generate_datasets.py unchanged, with `random` seeded first.
# The generator draws from the stdlib `random` (node masking, edge weights)
# and never seeds it, so two builds of the same CSV differed.
_SEEDED_GENERATOR = (
    "import random, runpy, sys\n"
    "seed, script = int(sys.argv[1]), sys.argv[2]\n"
    "random.seed(seed)\n"
    "sys.path.insert(0, script.rsplit('/', 1)[0])\n"
    "sys.argv = [script] + sys.argv[3:]\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


BUILD_RECORD = "build.json"   # beside each cached pickle: {"build_s": seconds}


def build_pickle(dir_data, config, generator, cache_root=None, key=""):
    """Return (directory holding `<data_set>.pkl`, seconds spent building it; 0 if reused).

    Upstream's DygDataset reads `{config.dir_data}/{data_set}.pkl`, but
    generate_datasets.py writes `{data_set}.pkl` into the current directory.
    This used to run the generator from /app, so on a three-node GPU cluster
    (2026-11-17) it spent 2 h 26 min building a pickle inside the container,
    exited 0, and the run then failed opening the one in the dataset
    directory -- which was never written, so every run would have built it
    again and failed the same way.

    The pickle is a function of three things, and is cached under all three:
    the CSV (`data_set`, `neg`) and the seed. The generator reads no other
    option (data_set, dir_data and neg are the only `config.` fields in it),
    and its only randomness is the stdlib `random`, seeded here. A cache named
    after `data_set` alone would hand a run with another `NEG` the pickle of
    the first one.

    The generator runs in a scratch directory and the result is moved into
    place with os.replace, so a run killed mid-build, or two building at once,
    cannot leave a truncated pickle that a later run takes for a finished one.
    An exit 0 that leaves no pickle raises.

    The cache sits under `cache_root` (default `dir_data`): on the snapshot
    track the CSV is written to a scratch directory, and the pickle is kept
    beside the track's edges.csv instead, with `key` naming that file's
    sha256 so a rebuilt track cannot be handed an old pickle.

    The build time is returned so the run can record it: a run that reuses a
    pickle spends none, and the benchmark's 4 h budget counts the build for
    every run of the same seed. So a
    build also writes it to BUILD_RECORD beside the pickle, before the pickle
    is moved into place, and a run that reuses the pickle reads it back: the
    third value returned is that recorded time (None when the record is
    missing), which a run under _TIME_BUDGET_S charges to its own clock.
    """
    cache = (Path(cache_root) if cache_root is not None else dir_data) / ".generaldyg" / \
        f"{config.data_set}-neg{config.neg}-seed{config.seed}{key}"
    target = cache / f"{config.data_set}.pkl"
    record = cache / BUILD_RECORD
    if target.is_file():
        recorded = json.loads(record.read_text())["build_s"] if record.is_file() else None
        info(f"[INFO] Using {target} (built in "
             + ("an unrecorded time)" if recorded is None else f"{recorded / 60:.1f} min)"))
        return cache, 0.0, recorded
    csv = dir_data / f"{config.data_set}_0.5_0.{config.neg}.csv"
    if not csv.is_file():
        raise FileNotFoundError(f"{csv}: the generator's input for neg={config.neg}")
    cache.mkdir(parents=True, exist_ok=True)
    # A fresh name every time: a pid repeats across containers (the runner's
    # children start near 100), and a run stopped mid-build leaves its scratch
    # directory behind, so a pid-named one made a later run fail before it began.
    scratch = Path(tempfile.mkdtemp(prefix=".build-", dir=cache))
    started = time.monotonic()
    try:
        info(f"[INFO] Building {target} from {csv.name}, generator seeded with "
             f"{config.seed} (upstream's generate_datasets.py, run once)")
        subprocess.run(
            ["python3", "-c", _SEEDED_GENERATOR, str(config.seed),
             str(generator),
             "--dir_data", str(dir_data),
             "--data_set", config.data_set,
             "--neg", str(config.neg)],
            check=True, cwd=scratch,
            env=dict(os.environ, PYTHONHASHSEED=str(config.seed)),
        )
        built = scratch / f"{config.data_set}.pkl"
        if not built.is_file():
            raise RuntimeError(
                f"generate_datasets.py exited 0 but wrote no {built.name} in {scratch}")
        built_s = time.monotonic() - started
        written = scratch / BUILD_RECORD
        written.write_text(json.dumps({"build_s": built_s, "source": "measured by the builder"}) + "\n")
        os.replace(written, record)   # first: a pickle never sits without its record
        os.replace(built, target)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    info(f"[OK] Built {target} in {built_s / 60:.1f} min")
    return cache, built_s, 0.0
