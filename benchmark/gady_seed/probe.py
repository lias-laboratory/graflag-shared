"""Run sitecustomize.py's probe in GADY's own registry image, at a few seeds.

For understanding only (tree node gady-seed): nothing here enters a table, and
the campaign's GADY results stay as they ran. The probe runs with `docker run`
on the manager, outside Swarm, so it refuses to start while any Swarm task is
on the manager's node: it would share that task's GPU and the task's
peak_gpu_mb, which nvidia-smi gives per device, would include the probe.

    python3 probe.py --config CFG [--dataset snap_uci_inj10] [--seeds 0 142]
                     [--steps 3] [--out private] [--dry-run]

The container gets the environment a GADY service gets (graflag's own
_build_service_env, with the method's .env read from the share), plus
_N_EPOCH=1, the seed, PROBE_STEPS and PYTHONPATH pointing at the probe. Its
output directory is a temporary directory on the manager, removed afterwards,
so nothing is written to the share. The [DBG] lines and the run's last lines
are saved to <out>/probe-<dataset>-seed<seed>.log.
"""
import argparse
import logging
import re
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", default="snap_uci_inj10")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 142])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=1800)
    ap.add_argument("--out", default=str(HERE / "private"))
    ap.add_argument("--dry-run", action="store_true", help="check the node and the image, print nothing secret, run nothing")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", a.dataset):
        raise SystemExit(f"[ERROR] bad dataset name {a.dataset!r}")
    logging.disable(logging.INFO)

    from graflag.core import GraFlag
    gf = GraFlag(config_file=a.config, interactive=False)
    shared = gf.config.remote_shared_dir
    image = f"{gf.config.manager_ip}:5000/gady:latest"

    def sh(cmd, check=True):
        r = gf.ssh.execute(cmd)
        if check and r.returncode != 0:
            raise RuntimeError(f"remote command failed ({r.returncode}): {r.stderr.strip()[-400:]}")
        return r

    # The registry is a Swarm service on this node too, and holds no GPU: count
    # only GraFlag's experiment and evaluation tasks.
    names = sh("docker ps --filter label=com.docker.swarm.task.id "
               "--format '{{.Label \"com.docker.swarm.service.name\"}}'").stdout.split()
    busy = [n for n in names if n.startswith(("exp__", "eval__"))]
    if busy:
        raise SystemExit(f"[ERROR] {len(busy)} GraFlag task(s) running on the manager's node; the probe would "
                         f"share its GPU. Run it when the node is free.")
    sh(f"docker image inspect {shlex.quote(image)} > /dev/null")
    sh(f"test -s {shlex.quote(shared)}/datasets/{a.dataset}/edges.csv")
    print(f"[OK] manager node free, GADY image present, {a.dataset} on the share")
    if a.dry_run:
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = sh("mktemp -d /tmp/gady-seed-probe-XXXXXX").stdout.strip()
    if not re.fullmatch(r"/tmp/gady-seed-probe-[A-Za-z0-9]{6}", tmp):
        raise RuntimeError(f"unexpected temporary directory {tmp!r}")
    try:
        hook = (HERE / "sitecustomize.py").read_text()
        sh(f"mkdir -p {tmp}/dbg && cat > {tmp}/dbg/sitecustomize.py << 'PROBE_EOF'\n{hook}\nPROBE_EOF")
        for seed in a.seeds:
            exp = f"{tmp}/exp-{seed}"
            sh(f"mkdir -p {exp} && chmod 777 {exp}")
            env = gf.docker._build_service_env("gady", a.dataset, "unused", {"N_EPOCH": 1, "SEED": seed},
                                               gpu_required=True)
            env = [e for e in env if not e.startswith(("EXP=", "GRAFLAG_NODE="))]
            env += [f"EXP={exp}/", f"PYTHONPATH={tmp}/dbg", f"PROBE_STEPS={a.steps}"]
            envargs = " ".join(f"-e {shlex.quote(e)}" for e in env)
            cmd = (f"timeout {a.timeout_s} docker run --rm --gpus all --network none "
                   f"-v {shlex.quote(shared)}:{shlex.quote(shared)}:ro -v {tmp}:{tmp} "
                   f"{envargs} {shlex.quote(image)} 2>&1 | tail -c 400000")
            t0 = time.time()
            r = sh(cmd, check=False)
            text = r.stdout
            keep = [l for l in text.splitlines() if "[DBG]" in l]
            tail = text.splitlines()[-25:]
            log = out / f"probe-{a.dataset}-seed{seed}.log"
            log.write_text(f"# GADY probe, {a.dataset}, seed {seed}, {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, "
                           f"{time.time() - t0:.0f} s\n" + "\n".join(keep) + "\n# --- last lines\n" + "\n".join(tail) + "\n")
            print(f"[INFO] seed {seed}: {len(keep)} probe lines -> {log}")
    finally:
        sh(f"rm -rf -- {tmp}", check=False)


if __name__ == "__main__":
    sys.exit(main())
