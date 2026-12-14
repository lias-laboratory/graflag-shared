#!/usr/bin/env python3
"""Run a list of GraFlag experiments end to end: run, evaluate, verify.

    python3 validation/campaign.py JOBS.json --config CLUSTER.env --out LOG.jsonl
        [--workers 4] [--only METHOD ...] [--timeout-s SECONDS] [--resume]

--timeout-s stops a run once it has been *running* (queued time for a GPU does
not count) for that long, and records it as timed out; a job's own
"timeout_s" overrides it. When the first seed of a pair (method, dataset,
label, parameters other than SEED) times out, or fails by running out of GPU
or host memory, the pair's other seeds are recorded as skipped instead of run:
a method that cannot finish one seed in the limit will not finish five, and the
memory a run needs depends on the graph, not on the seed. A failed run's
`resource_limit` says which memory ran out.

--resume skips jobs whose outcome --out already records (a terminal status, or
skipped), so a campaign interrupted by a lost connection picks up where it
stopped. It also adopts the runs the interrupted driver left on the cluster: an
experiment created since the campaign began, with no outcome recorded, whose
method, dataset, device and parameters match a pending job is waited for,
evaluated and verified as that job's run (`adopted` in its row) instead of
being launched a second time. If the share cannot be scanned for them, resume
refuses to start rather than risk duplicates. "Since the campaign began" is the
earliest experiment --out records; --since STAMP (an experiment name's
YYYYmmdd_HHMMSS) sets it when --out records none yet, as when a driver is
restarted before its first job has ended.

Creating <out>.drain (or --drain FILE) makes the workers take no new job and
exit once their current one has ended, for a restart that leaves nothing behind.

JOBS.json is a list of objects:

    {"method": "bond_dominant", "dataset": "bond_inj_cora",
     "params": {"SEED": 1}, "gpu": true, "build": true, "repeat": 1}

"gpu": true reserves the node's one GPU, which also keeps the run alone on
its node. "exclusive": true (graflag run --exclusive) instead reserves more
than half of a node's CPUs, so a CPU method runs alone without holding a GPU;
the key is passed to graflag only when a job sets it.

or, to replay a finished experiment through the CLI exactly as a user would
(`graflag run --from-config`), with "from_config" naming a local copy of its
service_config.json:

    {"method": "taddy", "dataset": "uci", "from_config": "cfg/taddy.json",
     "repeat": 5, "label": "repeat"}

Every job goes through the public client API (`graflag.core.GraFlag`), the
same calls `graflag run`, `graflag evaluate` and `graflag verify` make, with
`follow=False` so that several run at once. Jobs that share an image (the
seventeen `bond_*` methods share `bond_base`, and every job of one method its
image) wait for the first of them to build it: until that run's service
exists, which Swarm creates only once the image is built and pushed, not
until the run ends. (They used to wait for the whole first run: a 4 h first
run of a method held every other worker that had taken one of its jobs.) Each finished job appends one JSON line to --out with its outcome;
`collect.py` later joins those lines with what the experiments wrote on the
share. A job that fails is recorded with its error and the campaign goes on:
the point is to know which methods run, not to stop at the first that does
not.
"""

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from graflag.core import GraFlag

LOCK = threading.Lock()
NAME_LOCK = threading.Lock()
_last_name = {"value": None}


def image_key(shared_methods: Path, method: str) -> str:
    """The image a method runs in: its IMAGE= key, else its own name."""
    env = shared_methods / method / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("IMAGE="):
                return line.split("=", 1)[1].strip()
    return method


def unique_name(method: str, dataset: str) -> str:
    """A fresh experiment name; names carry a timestamp to the second."""
    with NAME_LOCK:
        while True:
            name = GraFlag.make_experiment_name(method, dataset)
            if name != _last_name["value"]:
                _last_name["value"] = name
                return name
            time.sleep(0.3)


def record(out: Path, row: dict) -> None:
    with LOCK:
        with out.open("a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


TERMINAL = ("completed", "failed", "stopped")


def pair_key(job: dict) -> tuple:
    """A job's identity without its seed: the seeds of one pair share it."""
    rest = {k: v for k, v in (job.get("params") or {}).items() if k != "SEED"}
    return (job["method"], job["dataset"], job.get("label", ""),
            json.dumps(rest, sort_keys=True))


def job_key(job: dict) -> tuple:
    """A job's full identity, as --resume matches it against recorded rows."""
    return (job["method"], job["dataset"], job.get("label", ""),
            json.dumps(job.get("params") or {}, sort_keys=True),
            int(job.get("repeat_index", 0)))


def seed_of(job: dict) -> int:
    params = job.get("params") or {}
    return int(params["SEED"]) if "SEED" in params else int(job.get("repeat_index", 0))


def recorded_keys(out: Path) -> set:
    """Jobs --out already holds an outcome for (a terminal status, or skipped)."""
    done = set()
    if not out.is_file():
        return done
    for line in out.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("skipped") or row.get("status") in TERMINAL:
            done.add(job_key(row))
    return done


def read_rows(out: Path) -> list:
    rows = []
    for line in (out.read_text().splitlines() if out.is_file() else []):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


SKIP_REASONS = {"timeout": "first seed timed out",
                "gpu_memory": "first seed ran out of GPU memory",
                "host_memory": "first seed ran out of host memory"}
# Checked in this order: torch.OutOfMemoryError contains "MemoryError".
GPU_OOM = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED")
HOST_OOM = ("DefaultCPUAllocator: can't allocate memory", "MemoryError", "std::bad_alloc")


def resource_limit(gf, name: str):
    """Whether a failed run ran out of memory: "gpu_memory", "host_memory" or None.

    The kernel's OOM killer ends a run with SIGKILL (exit 137) and leaves no
    traceback, so status.json is read first. A run stopped on purpose ends
    "stopped", not "failed", so a 137 here is the kernel. Otherwise the
    method's log, or the end of the output the runner saved, names the
    allocator that gave up.

    A node can also run out of memory without the OOM killer firing: it
    thrashes until its Docker agent misses the manager's heartbeat, and Swarm
    shuts the task down (CARD on Amazon on the CPU, 2026-12-01). The runner is
    killed with its method, so status.json still says "running", and nothing
    is logged. Such a run counts as out of host memory when the runner's own
    samples reached FULL_NODE of its node's RAM.
    """
    try:
        status = json.loads(gf.ssh.read_file(gf.config.remote_shared_dir,
                                             f"experiments/{name}/status.json") or "{}")
    except ValueError:
        status = {}
    if "exit code 137" in str(status.get("error", "")):
        return "host_memory"
    text = "\n".join(gf.get_logs(name, tail=80) or [])
    # The service's log can lack the end of the run when it is read: NetWalk's
    # MemoryError on snap_digg_inj10 (smoke-3, 2026-12-13) was missing from it
    # and recorded as a plain failure. The runner's saved output is complete
    # once the run has failed, so its end is read as well.
    try:
        saved = gf.ssh.read_file(gf.config.remote_shared_dir,
                                 f"experiments/{name}/method_output.txt") or ""
    except Exception:
        saved = ""
    text += "\n" + "\n".join(saved.splitlines()[-80:])
    if any(s in text for s in GPU_OOM):
        return "gpu_memory"
    if any(s in text for s in HOST_OOM):
        return "host_memory"
    if status.get("status") not in TERMINAL and status.get("node"):
        peak, total = memory_use(gf, name, status["node"])
        if peak and total and peak >= FULL_NODE * total:
            return "host_memory"
    return None


FULL_NODE = 0.9


def memory_use(gf, name: str, node: str):
    """(peak MiB the runner sampled, the node's RAM in MiB), in one remote call."""
    csv = shlex.quote(f"{gf.config.remote_shared_dir}/experiments/{name}/resources.csv")
    # csv.writer ends lines with \r\n: strip the \r, or the last header field
    # is "memory_mb\r".
    cmd = (f"awk -F, '{{sub(/\\r$/, \"\")}} NR==1{{for(i=1;i<=NF;i++) if($i==\"memory_mb\") c=i; next}} "
           f"c && $c+0>m{{m=$c+0}} END{{printf \"PEAK %.1f\\n\", m}}' {csv}; "
           f"echo NODE $(docker node inspect --format '{{{{.Description.Resources.MemoryBytes}}}}' "
           f"{shlex.quote(node)})")
    out = gf.ssh.execute(cmd).stdout or ""
    peak = re.search(r"^PEAK (\d+(?:\.\d+)?)$", out, re.M)
    total = re.search(r"^NODE (\d+)$", out, re.M)
    return (float(peak.group(1)) if peak else None,
            int(total.group(1)) / 2 ** 20 if total else None)


STAMP = re.compile(r"\d{8}_\d{6}")
SCAN = r'''
import glob, json, os
root, since = @ROOT@, @SINCE@
for d in sorted(glob.glob(os.path.join(root, "experiments", "exp__*"))):
    name = os.path.basename(d)
    if name.rsplit("__", 1)[-1] < since:
        continue
    try:
        cfg = json.load(open(os.path.join(d, "service_config.json")))
    except Exception:
        continue
    try:
        st = json.load(open(os.path.join(d, "status.json")))
    except Exception:
        st = {}
    env = cfg.get("env_contents") or {}
    print(json.dumps({"name": name, "method": cfg.get("method_name"),
                      "dataset": cfg.get("dataset"), "gpu": cfg.get("gpu_required"),
                      "exclusive": cfg.get("exclusive"),
                      "tag": cfg.get("tag"), "status": st.get("status"),
                      "status_ts": st.get("timestamp"),
                      "env": {k: v for k, v in env.items() if k.startswith("_")}}))
'''


def scan_experiments(gf, since: str) -> list:
    """Every experiment on the share named at or after `since`, in one remote call."""
    if not STAMP.fullmatch(since):
        raise ValueError(f"not an experiment timestamp: {since!r}")
    script = (SCAN.replace("@ROOT@", json.dumps(gf.config.remote_shared_dir))
                  .replace("@SINCE@", json.dumps(since)))
    result = gf.ssh.execute(f"python3 - <<'GRAFLAG_SCAN'\n{script}\nGRAFLAG_SCAN")
    if result.returncode != 0:
        raise RuntimeError(f"scan exited {result.returncode}: {(result.stderr or '')[:300]}")
    found = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    return [c for c in found if c["name"].rsplit("__", 1)[-1] >= since]


def match_adoptions(jobs: list, candidates: list, known: set) -> int:
    """Mark each pending job whose run is already on the cluster with job["_adopt"].

    A candidate matches a job when method, dataset, device, tag and every one
    of the job's parameters agree; the newest match wins, and each experiment
    is adopted by one job at most.
    """
    free = sorted((c for c in candidates if c["name"] not in known), key=lambda c: c["name"])
    used = set()
    for job in jobs:
        if job.get("from_config"):
            continue
        params = job.get("params") or {}
        for c in reversed(free):
            if c["name"] in used or (c["method"], c["dataset"]) != (job["method"], job["dataset"]):
                continue
            if bool(c.get("gpu")) != bool(job.get("gpu", True)):
                continue
            if bool(c.get("exclusive")) != bool(job.get("exclusive")):
                continue
            if (c.get("tag") or "latest") != job.get("tag", "latest"):
                continue
            if any(str((c.get("env") or {}).get("_" + k)) != str(v) for k, v in params.items()):
                continue
            job["_adopt"] = c
            used.add(c["name"])
            break
    return len(used)


def epoch(ts):
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (TypeError, ValueError):
        return None


def wait_terminal(gf, name: str, poll_s: float, limit_s: float) -> str:
    """Wait for an adopted run to end; capped like the watchdog."""
    for _ in range(int((limit_s + 7 * 24 * 3600) / poll_s) + 1):
        try:
            status = getattr(gf.get_experiment(name), "status", None)
        except Exception:
            status = None
        if status in TERMINAL:
            return status
        time.sleep(poll_s)
    raise RuntimeError(f"{name} did not end within the wait cap")


class DeployWatch(threading.Thread):
    """Call `callback` once the run's Swarm service exists.

    graflag run creates the service only after the image is built and pushed,
    so from then on the method's other jobs can use the image. Polls with its
    own GraFlag instance, like Watchdog; stops when `done` is set (the run
    ended, and the worker calls the callback itself) or after max_polls."""

    def __init__(self, make_gf, name: str, callback, poll_s: float = 30.0, max_polls: int = 20000):
        super().__init__(daemon=True)
        self.make_gf, self.name, self.callback = make_gf, name, callback
        self.poll_s, self.max_polls = min(poll_s, 15.0), max_polls
        self.done = threading.Event()

    def run(self):
        gf = None
        for _ in range(self.max_polls):
            try:
                gf = gf or self.make_gf()
                if gf.docker.service_exists(self.name):
                    self.callback()
                    return
            except Exception:
                gf = None
            if self.done.wait(self.poll_s):
                return


class Watchdog(threading.Thread):
    """Stop a run that has been running, not queued, for longer than limit_s.

    It polls with its own GraFlag instance (made on first use) so that it never
    shares a Docker connection with the worker blocked in run(). The worker sets
    `done` when run() returns; the poll count is capped as well, so a watchdog
    cannot outlive its job by more than a week even if `done` is never set.
    """

    def __init__(self, make_gf, name: str, limit_s: float, poll_s: float = 30.0,
                 running_since: float = None):
        super().__init__(daemon=True)
        self.make_gf, self.name, self.limit_s, self.poll_s = make_gf, name, limit_s, poll_s
        # For an adopted run: when it began running (epoch seconds), so the
        # time it ran before this driver started still counts.
        self.running_since = running_since
        self.done = threading.Event()
        self.fired = False
        self.error = None
        self.max_polls = int((limit_s + 7 * 24 * 3600) / poll_s) + 1

    def run(self):
        gf, started = None, None
        for _ in range(self.max_polls):
            if self.done.wait(self.poll_s):
                return
            try:
                gf = gf or self.make_gf()
                info = gf.get_experiment(self.name)
            except Exception:
                continue
            status = getattr(info, "status", None)
            if status in TERMINAL:
                return
            if status != "running":
                continue
            if started is None:
                ran = max(0.0, time.time() - self.running_since) if self.running_since else 0.0
                started = time.monotonic() - ran
            if time.monotonic() - started > self.limit_s:
                try:
                    gf.stop(self.name)
                    self.fired = True
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                return


EXP_DIR_LINE = re.compile(r"Experiment directory: \S*/experiments/(exp__\S+)")


def replay(config: str, path: str, log: Path, row: dict) -> str:
    """`graflag run --from-config PATH`, the command a user replays with.

    The CLI names the experiment itself, to the second, so launches are
    serialised until it has printed the directory it chose.
    """
    cmd = ["graflag", "--config", os.path.expanduser(config), "run",
           "--from-config", path]
    with NAME_LOCK:
        fh = log.open("w")
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        name = None
        for line in proc.stdout:
            fh.write(line)
            m = EXP_DIR_LINE.search(line)
            if m:
                name = m.group(1)
                break
        time.sleep(1.2)
    row["experiment"] = name
    for line in proc.stdout:
        fh.write(line)
    proc.wait()
    fh.close()
    row["run_ok"] = proc.returncode == 0
    if proc.returncode != 0:
        row["run_error"] = f"graflag run --from-config exited {proc.returncode}; see {log}"
    return name


def run_job(gf: GraFlag, job: dict, build: bool, config: str = "",
            logdir: Path = Path("."), limit_s: float = 0, make_gf=None,
            poll_s: float = 30.0, on_deployed=None) -> dict:
    row = {"method": job["method"], "dataset": job["dataset"],
           "params": job.get("params") or {}, "gpu": job.get("gpu", True),
           "build": build, "label": job.get("label", "")}
    if job.get("exclusive"):
        row["exclusive"] = True
    limit_s = float(job.get("timeout_s") or limit_s or 0)
    if limit_s:
        row["timeout_s"] = limit_s
    t0 = time.time()
    if job.get("from_config"):
        row["from_config"] = job["from_config"]
        log = logdir / f"replay_{job['method']}_{job.get('repeat_index', 0)}_{int(t0)}.log"
        name = replay(config, job["from_config"], log, row)
        if name is None:
            row["run_wall_s"] = round(time.time() - t0, 1)
            return row
    else:
        adopt = job.get("_adopt")
        name = adopt["name"] if adopt else unique_name(job["method"], job["dataset"])
        row["experiment"] = name
        if adopt:
            row["adopted"] = True
        dog, deployed = None, None
        if on_deployed is not None:
            if adopt:
                on_deployed()          # an adopted run's image exists already
            elif make_gf is not None:
                deployed = DeployWatch(make_gf, name, on_deployed, poll_s=poll_s)
                deployed.start()
        if limit_s and make_gf is not None:
            since = epoch(adopt.get("status_ts")) if adopt and adopt.get("status") == "running" else None
            dog = Watchdog(make_gf, name, limit_s, poll_s=poll_s, running_since=since)
            dog.start()
        try:
            if adopt:
                status = wait_terminal(gf, name, poll_s, limit_s)
                row["run_ok"] = status == "completed"
                if status != "completed":
                    row["run_error"] = f"adopted run ended {status}"
            else:
                gf.run(job["method"], job["dataset"], build=build,
                       gpu=job.get("gpu", True), method_params=row["params"] or None,
                       exp_name=name, follow=False, tag=job.get("tag", "latest"),
                       # Only when asked: a graflag older than --exclusive refuses the keyword.
                       **({"exclusive": True} if job.get("exclusive") else {}))
                row["run_ok"] = True
        except Exception as exc:  # recorded, not raised: see the module docstring
            row["run_ok"] = False
            row["run_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if deployed is not None:
                deployed.done.set()
            if dog is not None:
                dog.done.set()
                dog.join(timeout=5)
                row["timed_out"] = dog.fired
                if dog.error:
                    row["timeout_error"] = dog.error
    row["run_wall_s"] = round(time.time() - t0, 1)

    try:
        info = gf.get_experiment(name) if hasattr(gf, "get_experiment") else None
        row["status"] = getattr(info, "status", None)
    except Exception as exc:
        row["status_error"] = str(exc)
    # gf.run returns normally for a run that ended stopped, which is what the
    # watchdog's stop looks like from here: only a completed run is ok.
    if row.get("status") in TERMINAL and row["status"] != "completed":
        row["run_ok"] = False
        if row.get("timed_out"):
            row.setdefault("run_error", f"stopped at the {limit_s:.0f} s time limit")

    if row.get("status") == "failed" and name:
        try:
            row["resource_limit"] = resource_limit(gf, name)
        except Exception as exc:
            row["resource_limit_error"] = f"{type(exc).__name__}: {exc}"

    if row["run_ok"] and row.get("status") == "completed" and not job.get("no_eval"):
        t1 = time.time()
        try:
            gf.evaluate(name, follow=False)
            row["eval_ok"] = True
        except Exception as exc:
            row["eval_ok"] = False
            row["eval_error"] = f"{type(exc).__name__}: {exc}"
        row["eval_wall_s"] = round(time.time() - t1, 1)
        try:
            report = gf.verify(name)
            row["verify"] = {"failed": report.failed, "warned": report.warned,
                             "passed": report.passed,
                             "findings": report.findings}
        except Exception as exc:
            row["verify_error"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--label-suffix", default="",
                    help="appended to every job's label (scaling.sh: -n1, -n2, -n3)")
    ap.add_argument("--methods-dir", default=str(Path(__file__).resolve().parents[1] / "methods"),
                    help="checkout used to read IMAGE= keys")
    ap.add_argument("--timeout-s", type=float, default=0,
                    help="stop a run after this long in 'running' (0: no limit)")
    ap.add_argument("--resume", action="store_true",
                    help="skip jobs --out already records an outcome for, and adopt "
                         "their runs still on the cluster")
    ap.add_argument("--since", default=None,
                    help="with --resume: adopt runs named at or after this YYYYmmdd_HHMMSS "
                         "stamp, for a campaign whose --out records no experiment yet")
    ap.add_argument("--drain", default=None,
                    help="when this file exists, take no new job (default: OUT.drain)")
    ap.add_argument("--poll-s", type=float, default=30.0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    def make_gf():
        return GraFlag(config_file=os.path.expanduser(args.config), interactive=False)

    jobs = json.loads(Path(args.jobs).read_text())
    if args.only:
        jobs = [j for j in jobs if j["method"] in args.only]
    expanded = []
    for job in jobs:
        for i in range(int(job.get("repeat", 1))):
            expanded.append(dict(job, repeat_index=i,
                                 label=job.get("label", "") + args.label_suffix))

    # The first seed of every pair runs before any other seed, so that a pair
    # whose first seed times out can skip the rest.
    lowest = {}
    for job in expanded:
        pk = pair_key(job)
        lowest[pk] = min(lowest.get(pk, seed_of(job)), seed_of(job))
    size = {}
    for job in expanded:
        job["_first"] = seed_of(job) == lowest[pair_key(job)]
        size[pair_key(job)] = size.get(pair_key(job), 0) + 1
    expanded.sort(key=lambda j: not j["_first"])

    out = Path(args.out)
    drain = Path(args.drain) if args.drain else out.with_name(out.name + ".drain")
    limited = {}       # pair -> "timeout" | "gpu_memory" | "host_memory", from its first seed
    if args.resume:
        done = recorded_keys(out)
        rows = read_rows(out)
        before = len(expanded)
        resumed_first = {pair_key(j) for j in expanded if j["_first"] and job_key(j) in done}
        expanded = [j for j in expanded if job_key(j) not in done]
        print(f"[INFO] resume: {before - len(expanded)} of {before} jobs already recorded",
              flush=True)
        pending = {pair_key(j) for j in expanded}
        gf0 = None
        for row in rows:
            pk = pair_key(row)
            if pk not in pending or pk in limited or seed_of(row) != lowest.get(pk):
                continue
            if row.get("timed_out"):
                limited[pk] = "timeout"
            elif row.get("resource_limit"):
                limited[pk] = row["resource_limit"]
            elif row.get("status") == "failed" and row.get("experiment"):
                # A row written before failures were classified, or before
                # the classifier recognised how this one ended.
                gf0 = gf0 or make_gf()
                reason = resource_limit(gf0, row["experiment"])
                if reason:
                    limited[pk] = reason
        known = {r.get("experiment") for r in rows
                 if r.get("skipped") or r.get("status") in TERMINAL}
        stamps = [r["experiment"].rsplit("__", 1)[-1] for r in rows
                  if r.get("experiment") and STAMP.fullmatch(r["experiment"].rsplit("__", 1)[-1])]
        if args.since:
            if not STAMP.fullmatch(args.since):
                raise SystemExit(f"[ERROR] --since {args.since!r} is not a YYYYmmdd_HHMMSS stamp")
            stamps.append(args.since)
        if expanded and stamps:
            gf0 = gf0 or make_gf()
            try:
                candidates = scan_experiments(gf0, min(stamps))
            except Exception as exc:
                raise SystemExit(f"[ERROR] resume: cannot scan the share for runs to adopt "
                                 f"({type(exc).__name__}: {exc}); not starting, so that no "
                                 f"run is launched twice")
            n = match_adoptions(expanded, candidates, known)
            print(f"[INFO] resume: adopting {n} run(s) already on the cluster", flush=True)
            # Adopted runs are already going: pick them up first, so that their
            # time limit is watched from the start.
            expanded.sort(key=lambda j: (not j.get("_adopt"), not j["_first"]))
    else:
        resumed_first = set()
    first_done = {pk: threading.Event() for pk, n in size.items() if n > 1}
    for pk in resumed_first:
        if pk in first_done:
            first_done[pk].set()

    methods_dir = Path(args.methods_dir)
    builders = {}      # image -> Event set once its first job has built it
    first = {}         # image -> index of the job that builds it
    for idx, job in enumerate(expanded):
        key = image_key(methods_dir, job["method"])
        job["_image"] = key
        if job.get("build", False) and key not in first:
            first[key] = idx
            builders[key] = threading.Event()

    out.parent.mkdir(parents=True, exist_ok=True)
    q = queue.Queue()
    for idx, job in enumerate(expanded):
        q.put((idx, job))

    def worker(n):
        gf = make_gf()
        while True:
            if drain.exists():
                print(f"[INFO] {time.strftime('%H:%M:%S')} worker {n}: {drain} exists; "
                      f"taking no new job", flush=True)
                return
            try:
                idx, job = q.get_nowait()
            except queue.Empty:
                return
            pk = pair_key(job)
            if not job["_first"] and pk in first_done:
                if not first_done[pk].is_set():
                    q.put((idx, job))          # its first seed is still running
                    time.sleep(min(args.poll_s, 30.0))
                    continue
                if pk in limited:
                    why = SKIP_REASONS[limited[pk]]
                    record(out, {"method": job["method"], "dataset": job["dataset"],
                                 "params": job.get("params") or {},
                                 "label": job.get("label", ""),
                                 "repeat_index": job.get("repeat_index", 0),
                                 "skipped": why, "skip_reason": limited[pk], "worker": n})
                    print(f"[INFO] {time.strftime('%H:%M:%S')} skip {job['method']} on "
                          f"{job['dataset']} seed {seed_of(job)}: {why}", flush=True)
                    continue
            key = job["_image"]
            build = first.get(key) == idx
            if key in builders and not build:
                builders[key].wait()
            t = time.strftime("%H:%M:%S")
            print(f"[INFO] {t} worker {n}: {job['method']} on {job['dataset']}"
                  f"{' (build)' if build else ''}", flush=True)
            try:
                row = run_job(gf, job, build, config=args.config,
                              logdir=out.parent, limit_s=args.timeout_s,
                              make_gf=make_gf, poll_s=args.poll_s,
                              on_deployed=builders[key].set if build else None)
            except Exception:
                row = {"method": job["method"], "dataset": job["dataset"],
                       "run_ok": False, "run_error": traceback.format_exc()}
            finally:
                if build:
                    builders[key].set()
            if job["_first"]:
                if row.get("timed_out"):
                    limited[pk] = "timeout"
                elif row.get("resource_limit"):
                    limited[pk] = row["resource_limit"]
            if job["_first"] and pk in first_done:
                first_done[pk].set()
            row["repeat_index"] = job.get("repeat_index", 0)
            row["worker"] = n
            record(out, row)
            v = row.get("verify") or {}
            print(f"[INFO] {time.strftime('%H:%M:%S')} done {row.get('experiment')}: "
                  f"status={row.get('status')} run_ok={row.get('run_ok')} "
                  f"verify_failed={v.get('failed')} "
                  f"{row.get('run_error', '')[:200]}", flush=True)

    threads = [threading.Thread(target=worker, args=(n,), daemon=True)
               for n in range(args.workers)]
    for t in threads:
        t.start()
        time.sleep(2)
    for t in threads:
        t.join()
    print("[OK] campaign finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
