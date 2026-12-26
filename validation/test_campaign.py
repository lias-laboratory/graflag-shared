"""Fake-backend check of campaign.py: limits, skips, resume, adoption, drain.

    python3 -B validation/test_campaign.py [CAMPAIGN_PY] [TMP_DIR]

No cluster and no network: campaign.py runs against a fake GraFlag whose
"share" is a dict. Covers
  - --timeout-s counting running time only, and the first-seed skip after it;
  - the first-seed skip after running out of GPU memory (traceback in the log)
    or host memory (exit 137, no traceback; or a node that filled its RAM
    until Swarm shut the task down, runner killed, no status recorded; or a
    MemoryError only in the output the runner saved, not in the service's log), and
    rows written before failures were classified, or classified as None by an
    older classifier;
  - --resume adopting a run still going, and one that completed while no
    driver was watching, without launching either again; not adopting an
    experiment older than the campaign; counting the time an adopted run had
    already been running against the limit;
  - --resume refusing to start when the share cannot be scanned;
  - the drain file;
  - "exclusive": passed to graflag only when a job sets it, and part of the
    adoption match;
  - a method's other jobs start once its first job's service exists (its
    image is built and pushed), not when that first run ends, an adopted
    first run included;
  - --since, adopting runs of a campaign whose log records no row yet.
"""
import importlib.util, itertools, json, re, sys, tempfile, threading, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "campaign.py"
TMP = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="campaign-test-"))
TMP.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("campaign", SRC)
campaign = importlib.util.module_from_spec(spec)
sys.modules["graflag.core"] = SimpleNamespace(GraFlag=None)   # replaced below
spec.loader.exec_module(campaign)

# method -> (queued_s, running_s, final status, error in status.json, log lines)
GPU_LOG = ["Starting training...", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 29.68 GiB."]
METHODS = {"slow": (0.0, 3.0, "completed", None, []),
           "fast": (0.0, 0.2, "completed", None, ["done"]),
           "queued": (1.5, 0.4, "completed", None, []),
           "oomgpu": (0.0, 0.1, "failed", "RuntimeError: Method execution failed with exit code 1", GPU_LOG),
           "oomhost": (0.0, 0.1, "failed", "RuntimeError: Method execution failed with exit code 137", ["Starting training...", "Killed"]),
           "oomnode": (0.0, 0.1, "failed", None, []),
           "killed": (0.0, 0.1, "failed", None, []),
           "oomsaved": (0.0, 0.1, "failed", "RuntimeError: Method execution failed with exit code 1",
                        ["Starting training...", "WARNING: tf.Session is deprecated"]),
           "deploy": (0.0, 6.0, "completed", None, [])}   # longer than the workers' 2 s stagger x 2
# What the runner saved in method_output.txt, where the service's log lacks it
# (NetWalk's MemoryError on snap_digg_inj10, smoke-3, 2026-12-13).
SAVED = {"oomsaved": "Traceback (most recent call last):\n  File \"train_graflag.py\", line 125, in main\n"
                     "MemoryError: Unable to allocate 268. GiB for an array with shape (30360, 1186380) "
                     "and data type int64\n"}
BUILD_S = 0.5                                       # a build=True run's build, before its service exists
STARTED, ENDED = {}, {}                             # (method, dataset) -> monotonic time its service was created / ended
# A run Swarm shut down on a node: the runner never recorded an end, so
# status.json still says "running". Did its memory samples fill the node?
NODE_MB = 100587.6
KILLED = {"oomnode": 98977.0, "killed": 2000.0}
SHARE, LOCK = {}, threading.Lock()
COUNTER = itertools.count(100000)
RUNS, EVALS, STOPS = [], [], []
KWARGS = {}                                         # (method, dataset, seed) -> run()'s extra keywords
FLAGS = {"scan_fails": False}


def stamp_name(m, d, n):
    return f"exp__{m}__{d}__20261126_{n:06d}"


def iso(seconds_ago):
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


class FakeSSH:
    def read_file(self, shared, path):
        name = path.split("/")[1]
        with LOCK:
            e = SHARE.get(name)
        if path.endswith("/method_output.txt"):
            return SAVED.get(e["method"], "") if e else ""
        return json.dumps({"status": e.get("runner_status", e["status"]), "error": e.get("error"),
                           "node": e.get("node")}) if e else ""

    def execute(self, cmd):
        m = re.search(r"/experiments/(exp__[^/]+)/resources\.csv", cmd)
        if m:
            assert "docker node inspect" in cmd and "n1)" in cmd, cmd
            with LOCK:
                peak = SHARE[m.group(1)].get("peak_mb", 0.0)
            return SimpleNamespace(returncode=0, stdout=f"PEAK {peak:.1f}\nNODE {int(NODE_MB * 2 ** 20)}\n",
                                   stderr="")
        assert "GRAFLAG_SCAN" in cmd and "@ROOT@" not in cmd and "@SINCE@" not in cmd, cmd[:200]
        if FLAGS["scan_fails"]:
            return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connect timed out")
        with LOCK:
            lines = [json.dumps({"name": n, "method": e["method"], "dataset": e["dataset"],
                                 "gpu": e["gpu"], "exclusive": e.get("exclusive"),
                                 "tag": e["tag"], "status": e["status"],
                                 "status_ts": e.get("status_ts"), "env": e["env"]})
                     for n, e in SHARE.items()]
        return SimpleNamespace(returncode=0, stdout="\n".join(lines) + "\n", stderr="")


class FakeDocker:
    def service_exists(self, name):
        # Swarm's service lives from deployment (after the build) until run() removes it.
        with LOCK:
            e = SHARE.get(name)
            return bool(e) and e["status"] in ("queued", "running")


class FakeGraFlag:
    def __init__(self, config_file=None, interactive=False):
        self.ssh = FakeSSH()
        self.docker = FakeDocker()
        self.config = SimpleNamespace(remote_shared_dir="/shared")

    @staticmethod
    def make_experiment_name(m, d):
        return stamp_name(m, d, next(COUNTER))

    def run(self, method, dataset, exp_name=None, method_params=None, gpu=True, tag="latest", **kw):
        q, r, final, error, logs = METHODS[method]
        if kw.get("build"):
            time.sleep(BUILD_S)                     # no service until the image is built and pushed
        with LOCK:
            STARTED[(method, dataset)] = time.monotonic()
            RUNS.append((method, dataset, (method_params or {}).get("SEED")))
            KWARGS[(method, dataset, (method_params or {}).get("SEED"))] = dict(kw)
            SHARE[exp_name] = {"method": method, "dataset": dataset, "gpu": gpu, "tag": tag,
                               "exclusive": kw.get("exclusive", False),
                               "env": {"_" + k: str(v) for k, v in (method_params or {}).items()},
                               "status": "queued", "logs": logs}
        t0 = time.monotonic()
        for _ in range(1000):                       # capped wait
            with LOCK:
                e = SHARE[exp_name]
                if e["status"] == "stopped":
                    return
                el = time.monotonic() - t0
                e["status"] = "queued" if el < q else ("running" if el < q + r else final)
                if e["status"] == final:
                    ENDED[(method, dataset)] = time.monotonic()
                    e["error"] = error
                    if method in KILLED:
                        e.update(runner_status="running", node="n1", peak_mb=KILLED[method])
                    if final == "failed":
                        raise RuntimeError(f"Experiment {exp_name} failed.")
                    return
            time.sleep(0.02)
        raise RuntimeError("fake run never ended")

    def stop(self, name):
        with LOCK:
            SHARE[name]["status"] = "stopped"
            STOPS.append(name)

    def get_experiment(self, name):
        with LOCK:
            e = SHARE.get(name)
            if not e:
                return None
            if e["status"] == "running" and e.get("end_at") and time.monotonic() >= e["end_at"]:
                e["status"] = e["final"]
            return SimpleNamespace(status=e["status"])

    def get_logs(self, name, tail=100):
        with LOCK:
            return list(SHARE[name].get("logs", []))[-tail:]

    def evaluate(self, name, follow=False):
        EVALS.append(name)

    def verify(self, name):
        return SimpleNamespace(failed=0, warned=0, passed=1, findings=[])


campaign.GraFlag = FakeGraFlag


def job(m, s, d="d"):
    return {"method": m, "dataset": d, "params": {"SEED": s}, "label": "t"}


def rows_of(out):
    return [json.loads(l) for l in out.read_text().splitlines()]


def pick(rows, m, s, d="d"):
    found = [r for r in rows if r["method"] == m and r["dataset"] == d and r["params"].get("SEED") == s]
    assert len(found) == 1, (m, d, s, found)
    return found[0]


def main_with(jobs, *extra, timeout_s="1"):
    jf = TMP / "jobs.json"
    jf.write_text(json.dumps(jobs))
    sys.argv = ["campaign.py", str(jf), "--config", "x", "--out", str(OUT), "--workers", "3",
                "--timeout-s", timeout_s, "--poll-s", "0.1", "--methods-dir", str(TMP), *extra]
    campaign.main()


OUT = TMP / "out.jsonl"
if OUT.exists():
    OUT.unlink()

# --- 1. a fresh campaign: time limit, memory limits, first-seed skips ----------
jobs1 = ([job("slow", s) for s in range(3)] + [job("fast", s) for s in range(2)] +
         [job("queued", 0)] + [job("oomgpu", s) for s in range(3)] + [job("oomhost", s) for s in range(2)] +
         [job("oomnode", s) for s in range(2)] + [job("killed", s) for s in range(2)] +
         [job("oomsaved", s) for s in range(2)])
main_with(jobs1)
rows = rows_of(OUT)
assert pick(rows, "slow", 0)["timed_out"] is True and pick(rows, "slow", 0)["status"] == "stopped"
assert pick(rows, "slow", 0)["run_ok"] is False, "a run stopped at the time limit was recorded as ok"
assert all(pick(rows, "slow", s).get("skip_reason") == "timeout" for s in (1, 2)), "later seeds not skipped"
assert all(pick(rows, "fast", s)["status"] == "completed" and not pick(rows, "fast", s)["timed_out"] for s in (0, 1))
assert pick(rows, "queued", 0)["status"] == "completed", "queued time was counted against the limit"
assert pick(rows, "oomgpu", 0)["resource_limit"] == "gpu_memory", pick(rows, "oomgpu", 0)
assert all(pick(rows, "oomgpu", s)["skipped"] == "first seed ran out of GPU memory" for s in (1, 2))
assert pick(rows, "oomhost", 0)["resource_limit"] == "host_memory", pick(rows, "oomhost", 0)
assert pick(rows, "oomhost", 1)["skip_reason"] == "host_memory"
assert pick(rows, "fast", 0).get("resource_limit") is None
assert pick(rows, "oomnode", 0)["resource_limit"] == "host_memory", \
    f"a node that filled its RAM was not read as out of host memory: {pick(rows, 'oomnode', 0)}"
assert pick(rows, "oomnode", 1).get("skip_reason") == "host_memory", pick(rows, "oomnode", 1)
assert pick(rows, "killed", 0)["resource_limit"] is None, "a run killed with memory to spare read as OOM"
assert pick(rows, "killed", 1)["status"] == "failed", "the seed after a non-memory failure was skipped"
assert pick(rows, "oomsaved", 0)["resource_limit"] == "host_memory", \
    f"a MemoryError only in the saved output was not read as out of host memory: {pick(rows, 'oomsaved', 0)}"
assert pick(rows, "oomsaved", 1).get("skip_reason") == "host_memory", pick(rows, "oomsaved", 1)
assert not [r for r in RUNS if r[0] in ("oomgpu", "oomhost", "oomnode", "oomsaved") and r[2] != 0], \
    "a later seed of an OOM pair ran"
n1 = len(rows)

# --- 2. resume: adoption, stale experiment, running time already spent --------
# What an interrupted driver leaves behind: runs on the share with no row.
now = time.monotonic()
with LOCK:
    def seed(m, d, s, status, n, **kw):
        SHARE[stamp_name(m, d, n)] = dict({"method": m, "dataset": d, "gpu": True, "tag": "latest",
                                           "env": {"_SEED": str(s)}, "status": status, "logs": ["done"]}, **kw)
    seed("fast", "d", 2, "running", 200001, end_at=now + 0.5, final="completed")   # still going
    seed("fast", "d", 3, "completed", 200002)                                      # ended unwatched
    SHARE["exp__fast__d__20261125_235959"] = {"method": "fast", "dataset": "d", "gpu": True, "tag": "latest",
                                              "env": {"_SEED": "4"}, "status": "completed", "logs": []}
    # Running for 1.9 s already; ends on its own 1.0 s after adoption. With the
    # 2 s limit it must be stopped at once, not allowed to finish.
    seed("slow", "d2", 0, "running", 200003, status_ts=iso(1.9), end_at=now + 1.0, final="completed")
    # An old-format row: failed, not classified; the share says exit 137.
    SHARE[stamp_name("oomhost", "d3", 100999)] = {"method": "oomhost", "dataset": "d3", "gpu": True,
                                                  "tag": "latest", "env": {"_SEED": "0"}, "status": "failed",
                                                  "error": "RuntimeError: Method execution failed with exit code 137",
                                                  "logs": ["Killed"]}
    # A row the older classifier wrote as resource_limit None: Swarm shut the
    # task down on a node whose RAM it had filled (the case that classifier missed).
    SHARE[stamp_name("oomnode", "d4", 100998)] = {"method": "oomnode", "dataset": "d4", "gpu": True,
                                                  "tag": "latest", "env": {"_SEED": "0"}, "status": "failed",
                                                  "runner_status": "running", "node": "n1",
                                                  "peak_mb": KILLED["oomnode"], "logs": []}
with OUT.open("a") as fh:
    fh.write(json.dumps({"method": "oomnode", "dataset": "d4", "params": {"SEED": 0}, "label": "t",
                         "repeat_index": 0, "status": "failed", "run_ok": False, "resource_limit": None,
                         "experiment": stamp_name("oomnode", "d4", 100998)}) + "\n")
    fh.write(json.dumps({"method": "oomhost", "dataset": "d3", "params": {"SEED": 0}, "label": "t",
                         "repeat_index": 0, "status": "failed", "run_ok": False,
                         "experiment": stamp_name("oomhost", "d3", 100999)}) + "\n")
RUNS.clear(); EVALS.clear()
jobs2 = jobs1 + [job("fast", s) for s in (2, 3, 4)] + [job("slow", 0, "d2")] + [job("oomhost", s, "d3") for s in (0, 1)] + [job("oomnode", s, "d4") for s in (0, 1)]
main_with(jobs2, "--resume", timeout_s="2")
rows = rows_of(OUT)
launched = sorted((m, d, s) for m, d, s in RUNS)
assert launched == [("fast", "d", 4)], f"adopted runs were launched again, or the stale one adopted: {launched}"
a2, a3 = pick(rows, "fast", 2), pick(rows, "fast", 3)
assert a2.get("adopted") and a2["status"] == "completed" and a2["experiment"].endswith("200001"), a2
assert a3.get("adopted") and a3["status"] == "completed" and a3["experiment"] in EVALS, a3
assert not pick(rows, "fast", 4).get("adopted"), "an experiment older than the campaign was adopted"
s2 = pick(rows, "slow", 0, "d2")
assert s2.get("adopted") and s2["timed_out"] is True and s2["status"] == "stopped", \
    f"time an adopted run had already been running was not counted: {s2}"
assert pick(rows, "oomhost", 1, "d3")["skip_reason"] == "host_memory", "old-format OOM row not classified"
assert pick(rows, "oomnode", 1, "d4").get("skip_reason") == "host_memory", \
    "a row an older classifier left as None was not classified again on resume"
n2 = len(rows)

# --- 3. resume refuses to start when it cannot look for runs to adopt ---------
FLAGS["scan_fails"] = True
RUNS.clear()
try:
    main_with(jobs2 + [job("fast", 5)], "--resume")
    raise AssertionError("resume started without scanning for runs to adopt")
except SystemExit as exc:
    assert "cannot scan" in str(exc), exc
assert not RUNS and len(rows_of(OUT)) == n2
FLAGS["scan_fails"] = False

# --- 4. drain: no new job is taken -------------------------------------------
drain = OUT.with_name(OUT.name + ".drain")
drain.touch()
main_with(jobs2 + [job("fast", 5)], "--resume")
assert not RUNS and len(rows_of(OUT)) == n2, "a job was taken while draining"
drain.unlink()

# --- 5. a final resume runs only what is left ---------------------------------
main_with(jobs2 + [job("fast", 5)], "--resume")
assert RUNS == [("fast", "d", 5)] and len(rows_of(OUT)) == n2 + 1
main_with(jobs2 + [job("fast", 5)], "--resume")
assert len(rows_of(OUT)) == n2 + 1, "resume re-ran recorded jobs"

# --- 6. exclusive: passed only when asked, and part of the adoption match ------
OUT = TMP / "out-exclusive.jsonl"
if OUT.exists():
    OUT.unlink()
RUNS.clear(); KWARGS.clear()
main_with([dict(job("fast", 0, "e"), exclusive=True), job("fast", 1, "e")])
assert KWARGS[("fast", "e", 0)].get("exclusive") is True, KWARGS
assert "exclusive" not in KWARGS[("fast", "e", 1)], "passed to a graflag that may not know it"
rows = rows_of(OUT)
assert pick(rows, "fast", 0, "e").get("exclusive") is True and "exclusive" not in pick(rows, "fast", 1, "e")
with LOCK:   # a run that reserved no CPUs, still going: an exclusive job must not adopt it
    seed("fast", "e2", 0, "running", 300001, end_at=time.monotonic() + 0.3, final="completed")
RUNS.clear()
main_with([dict(job("fast", 0, "e"), exclusive=True), job("fast", 1, "e"),
           dict(job("fast", 0, "e2"), exclusive=True)], "--resume")
assert RUNS == [("fast", "e2", 0)], f"an exclusive job adopted a run that reserved no CPUs: {RUNS}"
assert not pick(rows_of(OUT), "fast", 0, "e2").get("adopted")

# --- 7. a method's other jobs wait for its image, not for its first run ---------
OUT = TMP / "out-deploy.jsonl"
if OUT.exists():
    OUT.unlink()
RUNS.clear()
main_with([dict(job("deploy", 0, d), build=True) for d in ("a", "b", "c")], timeout_s="0")
assert [r[1] for r in RUNS][0] == "a" and len(RUNS) == 3, RUNS
end_a = ENDED[("deploy", "a")]
for d in ("b", "c"):
    assert STARTED[("deploy", d)] < end_a - 0.5, (
        f"deploy on {d} started {STARTED[('deploy', d)] - STARTED[('deploy', 'a')]:.2f} s after a's service, "
        f"a ran {end_a - STARTED[('deploy', 'a')]:.2f} s: it waited for a's run, not for a's image")
    assert STARTED[("deploy", d)] > STARTED[("deploy", "a")], f"{d} started before a's image existed"
assert all(r["status"] == "completed" and not r["build"] for r in rows_of(OUT) if r["dataset"] != "a")
assert pick(rows_of(OUT), "deploy", 0, "a")["build"] is True

# --- 8. on resume, an adopted first run releases its method's other jobs at once -
OUT = TMP / "out-deploy-resume.jsonl"
if OUT.exists():
    OUT.unlink()
main_with([job("fast", 0, "z")], timeout_s="0")      # the campaign's first row: its start time
RUNS.clear()
with LOCK:   # the driver was stopped while deploy on x, its method's build job, was running
    seed("deploy", "x", 0, "running", next(COUNTER), status_ts=iso(0.1),
         end_at=time.monotonic() + 7.0, final="completed")
t0 = time.monotonic()
main_with([job("fast", 0, "z"), dict(job("deploy", 0, "x"), build=True), dict(job("deploy", 0, "y"), build=True)],
          "--resume", timeout_s="0")
assert ("deploy", "x", 0) not in RUNS, f"the adopted run was launched again: {RUNS}"
assert pick(rows_of(OUT), "deploy", 0, "x").get("adopted") is True
assert STARTED[("deploy", "y")] - t0 < 5.0, (
    f"deploy on y started {STARTED[('deploy', 'y')] - t0:.2f} s after the resume, the adopted run ends at 7 s: "
    f"it waited for the adopted run instead of using the image that run already has")

# --- 9. --since: a restart before any job ended still adopts, and never relaunches -
OUT = TMP / "out-since.jsonl"
if OUT.exists():
    OUT.unlink()
RUNS.clear()
n_since = next(COUNTER)
with LOCK:
    seed("deploy", "s1", 0, "running", n_since + 1, status_ts=iso(0.1),
         end_at=time.monotonic() + 7.0, final="completed")
t0 = time.monotonic()
main_with([dict(job("deploy", 0, "s1"), build=True), dict(job("deploy", 0, "s2"), build=True)],
          "--resume", "--since", stamp_name("x", "x", n_since).rsplit("__", 1)[-1], timeout_s="0")
assert ("deploy", "s1", 0) not in RUNS, f"--since did not adopt the run: it was launched again: {RUNS}"
assert pick(rows_of(OUT), "deploy", 0, "s1").get("adopted") is True
assert STARTED[("deploy", "s2")] - t0 < 5.0, "the adopted run did not release its method's image"
try:
    main_with([job("fast", 0, "s3")], "--resume", "--since", "yesterday")
    raise AssertionError("a malformed --since was accepted")
except SystemExit as e:
    assert "not a YYYYmmdd_HHMMSS stamp" in str(e), e

print(f"[OK] {n2 + 1} rows: time and memory limits, skips, adoption, stale runs, "
      f"refusal without a scan, drain, resume, exclusive and image waits behave")
