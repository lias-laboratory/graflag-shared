#!/usr/bin/env python3
"""DiffGAD without its test-label selection, against DiffGAD as published.

    python3 benchmark/label_free/compare.py \
        --published benchmark/tables/private/collected-all.json \
        --label-free benchmark/label_free/private/collected.json \
        --results benchmark/label_free/private/results \
        [--config ~/.config/graflag/<cluster>.env] --out-dir benchmark/label_free/private

DiffGAD publishes the one of its 500 per-timestep score vectors whose AUROC
against the test labels is highest; the label-free configuration
(`_SELECT=mean_over_timesteps`) publishes their mean. Each label-free run also
records, for the same trained model, what upstream's rule would have picked
and the AUROC at every timestep, so the gain from selecting on the labels is
read within one run, with no training-to-training variation in it:

    gain = label_selected_roc - auc_roc (the published, label-free AUROC)

The as-published runs at the same seed (Phase A) are a second, separate
training; `label_selected_roc` matching their AUROC shows the rebuilt image
trains the same model.

Completed label-free runs are read from RESULTS/<experiment>.json; with
--config a missing copy is fetched from the share first. Writes
label-free-compare.md and .json to --out-dir.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

LABEL_FREE = "mean_over_timesteps"


def select_of(row):
    return (row.get("params") or {}).get("SELECT", "test_labels")


def one_run(info):
    """The paired numbers of one label-free run, from its training_info."""
    by_t = [float(a) for a in info["roc_by_timestep"]]
    if not by_t:
        raise ValueError("roc_by_timestep is empty")
    free, chosen = float(info["auc_roc"]), float(info["label_selected_roc"])
    if abs(chosen - max(by_t)) > 1e-9:
        raise ValueError(f"label_selected_roc {chosen} is not the best timestep's AUROC {max(by_t)}")
    return {"label_free": free,
            "label_selected": chosen,
            "gain": chosen - free,
            "selected_timestep": int(info["label_selected_timestep"]),
            "timestep_median": statistics.median(by_t),
            "timestep_min": min(by_t),
            "timestep_max": max(by_t),
            "timesteps_above_mean": sum(a > free for a in by_t) / len(by_t)}


def summarise(per_seed, published):
    """per_seed: {seed: one_run dict}; published: {seed: AUROC of the as-published run}."""
    def ms(v):
        return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
                "n": len(v)} if v else None
    gains = [r["gain"] for r in per_seed.values()]
    same = [abs(r["label_selected"] - published[s]) for s, r in per_seed.items() if s in published]
    return {"label_free": ms([r["label_free"] for r in per_seed.values()]),
            "as_published": ms(list(published.values())),
            "gain": ms(gains),
            "gain_min": min(gains) if gains else None,
            "gain_max": max(gains) if gains else None,
            "reproduces_published_within": max(same) if same else None}


def fetch(experiments, results, config):
    from graflag.core import GraFlag
    from graflag.ssh import remote_path
    g = GraFlag(config_file=config, interactive=False)
    for e in experiments:
        out = results / f"{e}.json"
        if out.exists():
            continue
        cp = g.ssh.execute(f"cat {remote_path(g.config.remote_shared_dir, 'experiments', e, 'results.json')}")
        if cp.returncode != 0:
            raise RuntimeError(f"could not read {e}/results.json (exit {cp.returncode})")
        json.loads(cp.stdout)
        out.write_text(cp.stdout)


def f4(x):
    return "--" if x is None else f"{x:.4f}"


def markdown(report):
    lines = ["| Dataset | Seed | Label-free | Label-selected, same run | Gain | Timestep picked "
             "| Timesteps above the mean | As published (Phase A) |", "|---" * 8 + "|"]
    for ds, d in report["datasets"].items():
        for seed, r in d["per_seed"].items():
            lines.append(f"| {ds} | {seed} | {r['label_free']:.4f} | {r['label_selected']:.4f} "
                         f"| {r['gain']:+.4f} | {r['selected_timestep']} "
                         f"| {100 * r['timesteps_above_mean']:.0f}% | {f4(d['published'].get(seed))} |")
    lines += ["", "| Dataset | Label-free (runs) | As published (runs) | Gain, mean (min to max) "
              "| Label-selected vs Phase A, largest difference | Not completed |", "|---" * 6 + "|"]
    for ds, d in report["datasets"].items():
        s = d["summary"]
        lf = "--" if not s["label_free"] else f"{s['label_free']['mean']:.4f} +- {s['label_free']['sd']:.4f} ({s['label_free']['n']})"
        ap = "--" if not s["as_published"] else f"{s['as_published']['mean']:.4f} +- {s['as_published']['sd']:.4f} ({s['as_published']['n']})"
        g = "--" if not s["gain"] else f"{s['gain']['mean']:+.4f} ({s['gain_min']:+.4f} to {s['gain_max']:+.4f})"
        nc = ", ".join(f"seed {k}: {v}" for k, v in sorted(d["not_completed"].items())) or "--"
        lines.append(f"| {ds} | {lf} | {ap} | {g} | {f4(s['reproduces_published_within'])} | {nc} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--published", nargs="+", required=True)
    ap.add_argument("--label-free", nargs="+", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--config")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    published, free_rows = {}, {}
    for f in args.published:
        for r in json.load(open(f)):
            if r.get("method") == "diffgad" and select_of(r) == "test_labels" \
                    and r.get("status") == "completed" and not (r.get("verify") or {}).get("failed"):
                auc = (r.get("metrics") or {}).get("auc_roc")
                if auc is not None:
                    published.setdefault(r["dataset"], {}).setdefault(int(r["params"]["SEED"]), auc)
    for f in args.label_free:
        for r in json.load(open(f)):
            if r.get("method") == "diffgad" and select_of(r) == LABEL_FREE:
                free_rows.setdefault((r["dataset"], int(r["params"]["SEED"])), []).append(r)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    done = {k: [r for r in rs if r.get("status") == "completed" and r.get("run_ok")
                and not (r.get("verify") or {}).get("failed")] for k, rs in free_rows.items()}
    if args.config:
        fetch(sorted(r["experiment"] for rs in done.values() for r in rs), results,
              os.path.expanduser(args.config))

    report = {"datasets": {}}
    for ds in sorted({d for d, _ in free_rows}):
        per_seed, not_completed = {}, {}
        for (d, seed), rs in sorted(free_rows.items()):
            if d != ds:
                continue
            if not done[(d, seed)]:
                last = rs[-1]
                not_completed[seed] = ("timed out" if last.get("timed_out") else
                                       "skipped" if last.get("status") is None and not last.get("experiment")
                                       else f"failed ({last.get('status') or 'no status'})")
                continue
            r = done[(d, seed)][-1]
            j = json.loads((results / f"{r['experiment']}.json").read_text())
            info = j["metadata"]["summary"]["training_info"]
            per_seed[seed] = one_run(info)
            evaluated = (r.get("metrics") or {}).get("auc_roc")
            if evaluated is not None and abs(round(per_seed[seed]["label_free"], 4) - evaluated) > 1e-4:
                raise ValueError(f"{r['experiment']}: recorded AUROC {per_seed[seed]['label_free']} "
                                 f"but the evaluator gave {evaluated}")
        pub = published.get(ds, {})
        report["datasets"][ds] = {"per_seed": per_seed, "published": pub,
                                  "not_completed": not_completed, "summary": summarise(per_seed, pub)}

    out = Path(args.out_dir)
    (out / "label-free-compare.json").write_text(json.dumps(report, indent=1))
    (out / "label-free-compare.md").write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
