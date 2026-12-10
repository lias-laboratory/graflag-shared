"""How long each GeneralDyG pickle on the snapshot track took to build.

GeneralDyG builds its input pickle from the track and the seed (about 2 h on
btc_alpha) and a later run with the same dataset and seed reuses it. The
protocol charges that build to every run of the pair ("A preprocessing cache
counts against the budget", benchmark/PROTOCOL.md): a run that will reuse a
pickle gets 4 h minus the build's time. This reads the build times from the
runs' own logs, so the job maker can set each job's timeout_s.

A build is the pair of lines GeneralDyG's train_graflag.py logs around it,
"[INFO] Building <path> ..." and "[OK] Built <path>", each stamped by the
runner's logger; the time between them is the build. Read from the run's
method_output.txt, or from `docker service logs` while the service is still
there. All runs are read in one remote call.

    python3 benchmark/snapshot_track/pickle_builds.py --config FILE --out private/pickle-builds.json

The output maps "<dataset>/<seed>" to {"build_s", "experiment", "pickle"},
the pickle's path from datasets/ on.
Where two runs built the same pickle, the one that finished last is kept:
os.replace put its file in place.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "validation"))

PROBE = r'''
import glob, json, os, re, subprocess
root = @ROOT@
line = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - generaldyg - INFO - "
                  r"\[(INFO|OK)\] (Building|Built) (\S+\.pkl)")
for d in sorted(glob.glob(os.path.join(root, "experiments", "exp__generaldyg__snap_*"))):
    name = os.path.basename(d)
    out = os.path.join(d, "method_output.txt")
    if os.path.isfile(out):
        text = open(out, errors="replace").read()
    else:
        text = subprocess.run(["docker", "service", "logs", "--raw", name], capture_output=True,
                              text=True, errors="replace").stdout
    events = []
    for raw in text.splitlines():
        m = line.search(raw)
        if m:
            events.append([m.group(1), m.group(3), m.group(4)])
    print(json.dumps({"experiment": name, "events": events}))
'''


def stamp(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S,%f")


def builds(records):
    """{"<dataset>/<seed>": {...}} from the probe's records; pure, for tests."""
    found = {}
    for rec in records:
        started = {}
        for when, what, path in rec["events"]:
            if what == "Building":
                started[path] = stamp(when)
            elif path in started:
                # .../datasets/<dataset>/.generaldyg/<graph>-neg<n>-seed<seed>-track-<sha>/<graph>.pkl
                parts = Path(path).parts
                dataset = parts[parts.index(".generaldyg") - 1]
                seed = parts[parts.index(".generaldyg") + 1].split("-seed", 1)[1].split("-", 1)[0]
                end = stamp(when)
                key = f"{dataset}/{seed}"
                if key not in found or end > found[key]["_end"]:
                    found[key] = {"build_s": round((end - started.pop(path)).total_seconds(), 1),
                                  "experiment": rec["experiment"], "_end": end,
                                  # from datasets/ on: the share's own path is the cluster's
                                  "pickle": "/".join(parts[parts.index(".generaldyg") - 2:])}
    return {k: {f: v for f, v in row.items() if f != "_end"} for k, row in sorted(found.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from graflag.core import GraFlag
    from clusterenv import assert_private
    gf = GraFlag(config_file=args.config, interactive=False)
    script = PROBE.replace("@ROOT@", json.dumps(gf.config.remote_shared_dir))
    result = gf.ssh.execute(f"python3 - <<'GRAFLAG_PICKLES'\n{script}\nGRAFLAG_PICKLES")
    if result.returncode != 0:
        raise SystemExit(f"[ERROR] the probe failed: {result.stderr.strip()[:500]}")
    table = builds(json.loads(l) for l in result.stdout.splitlines() if l.startswith("{"))
    text = json.dumps(table, indent=1, sort_keys=True) + "\n"
    assert_private(text, args.out)
    Path(args.out).write_text(text)
    for key, row in table.items():
        print(f"[INFO] {key}: built in {row['build_s'] / 60:.1f} min by {row['experiment']}")
    print(f"[OK] {len(table)} build(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
