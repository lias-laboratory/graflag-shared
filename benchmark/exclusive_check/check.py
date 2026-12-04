#!/usr/bin/env python3
"""Judge the contested --exclusive check from collect.py's records.

    python3 benchmark/exclusive_check/check.py COLLECTED.json [--nodes 3]

Exit 0 passed, 1 failed, 2 inconclusive (the runs never contended).
"""
import argparse
import json
import sys


def most_at_once(spans):
    events = sorted([(a, 1) for a, b in spans] + [(b, -1) for a, b in spans])
    now = peak = 0
    for _, d in events:       # an end and a start at the same instant: the end first
        now += d
        peak = max(peak, now)
    return peak


def judge(rows, nodes):
    """(verdict, facts): verdict is 'passed', 'failed' or 'inconclusive'."""
    alive = [(r["service_created_ts"], r["method_end_ts"]) for r in rows
             if r.get("service_created_ts") is not None and r.get("method_end_ts") is not None]
    running = [(r["method_start_ts"], r["method_end_ts"], r.get("node"), r.get("experiment")) for r in rows
               if r.get("method_start_ts") is not None and r.get("method_end_ts") is not None]
    shared = sorted({(x, y) for a, b, n, x in running for c, d, m, y in running
                     if x < y and n == m and n is not None and a < d and c < b})
    facts = {"runs": len(rows),
             "completed_verified": sum(r.get("status") == "completed" and r.get("run_ok")
                                       and not (r.get("verify") or {}).get("failed") for r in rows),
             "most_alive": most_at_once(alive),
             "most_running": most_at_once([(a, b) for a, b, _, _ in running]),
             "shared_node_pairs": shared,
             "nodes_used": sorted({n for _, _, n, _ in running if n})}
    if facts["completed_verified"] < len(rows) or len(running) < len(rows) or shared \
            or facts["most_running"] > nodes:
        return "failed", facts
    if facts["most_alive"] <= nodes:
        return "inconclusive", facts
    return "passed", facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("collected")
    ap.add_argument("--nodes", type=int, default=3)
    args = ap.parse_args()
    rows = json.load(open(args.collected))
    verdict, facts = judge(rows, args.nodes)
    print(json.dumps(facts, indent=1))
    print(f"[{'OK' if verdict == 'passed' else 'WARN' if verdict == 'inconclusive' else 'ERROR'}] {verdict}")
    return {"passed": 0, "failed": 1, "inconclusive": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
