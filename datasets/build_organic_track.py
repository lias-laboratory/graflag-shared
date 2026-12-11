#!/usr/bin/env python3
"""Build one graph of the snapshot track's organic regime from a JODIE stream.

    python3 build_organic_track.py --graph wikipedia --raw ../jodie_wikipedia/wikipedia.csv --out .

The output is the snapshot track's file (SNAPSHOT_TRACK.md), edges.csv with
src,dst,time,snapshot,label per row in stream order, and track.json with
"regime": "organic" and "repeated_pairs": true, which graflag_runner's
load_track() reads only for an adapter that passes repeated_pairs=True.

JODIE's raw file has a header, then user_id,item_id,timestamp,state_label and
the interaction's features per line. What this does, in order:

1. Every interaction is kept, a pair as often as it occurs. The track's
   injected regime keeps a pair's first occurrence only, which here would
   drop most of the labels: on Wikipedia 136 of the 217 labelled interactions
   repeat a pair seen before, on MOOC 1,952 of 4,066.
2. Rows are sorted by timestamp, stably, so the file's order breaks ties.
   Timestamps are seconds from the stream's start, read exactly (as decimals):
   whole on Wikipedia and MOOC, which keep them; to the millisecond on
   Reddit, whose time column is therefore in milliseconds. track.json's
   time_unit_s (1 or 0.001) says which; anything finer is refused.
3. Users keep their ids; items are numbered after the users (item i becomes
   users + i), so src is the user, dst the item and src < dst.
4. The label is state_label, as published: 1 on a user's last interaction
   before the state change (a ban, a dropout). It stays wherever it falls,
   training snapshots included.
5. SNAPSHOTS snapshots of equal size by interaction count (row k of n is in
   snapshot k * SNAPSHOTS // n); the first half is the training part, the
   rest the test part, as in the injected regime.

The features are not carried: the track gives every method structure and
time only. Nothing is random, so there is no data seed. Pure Python, so it
runs wherever graflag-data builds it.
"""
import argparse
import hashlib
import json
import platform
from decimal import Decimal, InvalidOperation
from pathlib import Path

SNAPSHOTS = 14          # as the injected regime's uci, btc_alpha and digg
GRAPHS = ("mooc", "reddit", "wikipedia")
HEADER = "src,dst,time,snapshot,label"


def read_jodie(path):
    """(user, item, time, label) per interaction, in file order; refuses what is not JODIE's format."""
    rows = []
    with open(path) as f:
        head = f.readline().strip().split(",")
        if head[:4] != ["user_id", "item_id", "timestamp", "state_label"]:
            raise ValueError(f"{path}: header {head[:4]}, expected user_id,item_id,timestamp,state_label")
        for n, line in enumerate(f, start=2):
            u, i, t, y = line.split(",", 4)[:4]
            try:
                ts = Decimal(t)
            except InvalidOperation:
                raise ValueError(f"{path}:{n}: timestamp {t!r} is not a number") from None
            if float(y) not in (0.0, 1.0):
                raise ValueError(f"{path}:{n}: state_label {y!r} is not 0 or 1")
            user, item = int(u), int(i)
            if user < 0 or item < 0 or ts < 0:
                raise ValueError(f"{path}:{n}: a negative id or timestamp")
            rows.append((user, item, ts, int(float(y))))
    if not rows:
        raise ValueError(f"{path}: no interaction")
    return rows


def time_unit(rows, raw):
    """1 when every timestamp is whole seconds, else 0.001 when every one is whole milliseconds."""
    for unit in (Decimal(1), Decimal("0.001")):
        if all((r[2] / unit) == (r[2] / unit).to_integral_value() for r in rows):
            return unit
    raise ValueError(f"{raw}: a timestamp finer than a millisecond")


def build(graph, raw):
    rows = read_jodie(raw)
    rows = [r for _, r in sorted(enumerate(rows), key=lambda kr: (kr[1][2], kr[0]))]
    unit = time_unit(rows, raw)
    rows = [(u, i, int(t / unit), y) for u, i, t, y in rows]
    users = max(r[0] for r in rows) + 1
    items = max(r[1] for r in rows) + 1
    n = len(rows)
    first_test = SNAPSHOTS // 2
    out = []
    for k, (u, i, t, y) in enumerate(rows):
        out.append((u, users + i, t, k * SNAPSHOTS // n, y))
    train = [r for r in out if r[3] < first_test]
    test = [r for r in out if r[3] >= first_test]
    info = {
        "graph": graph, "regime": "organic", "repeated_pairs": True, "rate": None, "data_seed": None,
        "time_unit_s": float(unit),
        "source": "JODIE (Kumar et al., KDD 2019), state_label as published",
        "nodes": users + items, "users": users, "items": items, "interactions": n,
        "distinct_pairs": len({(r[0], r[1]) for r in out}),
        "snapshots": SNAPSHOTS, "train_snapshots": first_test, "first_test_snapshot": first_test,
        "train_edges": len(train), "test_normal_edges": sum(1 for r in test if r[4] == 0),
        "test_anomalous_edges": sum(r[4] for r in test), "train_labelled_edges": sum(r[4] for r in train),
    }
    return out, info


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(rows, info, raw, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "edges.csv"
    tmp = out / ".edges.csv.part"
    tmp.write_text(HEADER + "\n" + "".join(f"{a},{b},{c},{d},{e}\n" for a, b, c, d, e in rows))
    tmp.replace(csv)
    info = dict(info, raw_sha256=sha256(raw), edges_sha256=sha256(csv), python=platform.python_version())
    (out / "track.json").write_text(json.dumps(info, indent=1) + "\n")
    return csv, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graph", required=True, choices=GRAPHS)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    rows, info = build(args.graph, args.raw)
    csv, info = write(rows, info, args.raw, args.out)
    print(f"[OK] {args.graph}: {info['interactions']} interactions ({info['distinct_pairs']} pairs), "
          f"{info['nodes']} nodes, {info['snapshots']} snapshots ({info['train_snapshots']} train), "
          f"{info['test_anomalous_edges']} labelled in the test part, {info['train_labelled_edges']} in "
          f"training; wrote {csv}")


if __name__ == "__main__":
    main()
