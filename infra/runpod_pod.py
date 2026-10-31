"""
A bare RunPod pod driven over SSH: the route that worked where SkyPilot-on-RunPod stalled
(setup never started, a host stuck in INIT). The pod runs RunPod's PyTorch image, which hosts
keep cached (ready in ~30 s); the repo goes over as a tarball and ``uv sync`` installs the
locked dependencies (~10 s on a datacenter link). Pods cannot be stopped, only terminated, and
bill until then: always ``down``, and ``status`` confirms nothing is left.

    uv run python infra/runpod_pod.py up --gpu "NVIDIA A40" --count 3     # create, wait for SSH, sync
    uv run python infra/runpod_pod.py run "bash sweep.sh"                 # detached; output in ~/az/run.log
    uv run python infra/runpod_pod.py logs                                # tail of run.log
    uv run python infra/runpod_pod.py ssh "nvidia-smi"
    uv run python infra/runpod_pod.py get /tmp/probe.jsonl out.jsonl
    uv run python infra/runpod_pod.py down                                # terminate (and list what remains)
    uv run python infra/runpod_pod.py status                              # pods, spend per hour, balance

W&B: ``run`` writes the ``WANDB_*`` variables (environment, then the repo's ``.env``) to a root-only
file on the pod that the job sources, with the pod id and the local commit; ``.env`` itself is
never copied.

The API key comes from ``~/.runpod/config.toml`` (as the runpod CLI writes it), the SSH key is
``~/.ssh/id_ed25519.pub``, and the pod's id and address live in ``infra/.pod.json``.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import runpod

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(__file__).with_name(".pod.json")
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
REMOTE = "/root/az"
EXCLUDE = (".venv", "checkpoints", "__pycache__", "*.pyc", ".pytest_cache", "infra/.pod.json", ".env")   # .env: keys stay home
ENV_FILE = "/root/.az_env"                   # the job's secrets (W&B), written by `run`, readable by root only


def _key() -> str:
    text = (Path.home() / ".runpod" / "config.toml").read_text()
    return re.search(r'api_?key\s*=\s*"([^"]+)"', text, re.I).group(1)


def _state() -> dict:
    if not STATE.exists():
        sys.exit("no pod recorded in infra/.pod.json (run `up` first)")
    return json.loads(STATE.read_text())


def _ssh_args(st: dict) -> list[str]:
    return ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20", "-p", str(st["port"]), f"root@{st['ip']}"]


def ssh(cmd: str, stdin=None, check: bool = True) -> subprocess.CompletedProcess:
    args = _ssh_args(_state())
    if stdin is None:
        args.insert(1, "-n")
    return subprocess.run([*args, cmd], stdin=stdin, check=check)


def wait_ssh(pod_id: str, limit: float) -> dict | None:
    """Poll until the pod exposes its public SSH port; ``None`` after ``limit`` seconds."""
    t0 = time.time()
    while time.time() - t0 < limit:
        rt = (runpod.get_pod(pod_id) or {}).get("runtime") or {}
        for port in rt.get("ports") or []:
            if port["privatePort"] == 22 and port["isIpPublic"]:
                print(f"ssh ready after {time.time() - t0:.0f}s")
                return {"ip": port["ip"], "port": port["publicPort"]}
        time.sleep(10)
    return None


def cmd_up(a) -> None:
    if STATE.exists():
        sys.exit(f"a pod is already recorded ({json.loads(STATE.read_text())['id']}); `down` it first")
    pub = (Path.home() / ".ssh" / "id_ed25519.pub").read_text().strip()
    pod = runpod.create_pod(name=a.name, image_name=a.image, gpu_type_id=a.gpu, gpu_count=a.count, cloud_type="SECURE",
                            container_disk_in_gb=a.disk, min_vcpu_count=a.min_vcpu, ports="22/tcp", start_ssh=True,
                            env={"PUBLIC_KEY": pub})
    STATE.write_text(json.dumps({"id": pod["id"]}))
    print(f"created {pod['id']}: {a.count}x {a.gpu} at ${pod.get('costPerHr', '?')}/h")
    addr = wait_ssh(pod["id"], a.wait)
    if addr is None:
        print(f"no SSH after {a.wait:.0f}s: terminating")
        cmd_down(a)
        sys.exit(1)
    STATE.write_text(json.dumps({"id": pod["id"], **addr}))
    cmd_sync(a)


def cmd_sync(a) -> None:
    """Tar the working tree over SSH (the image has no rsync), then ``uv sync``."""
    excl = [f"--exclude={e}" for e in EXCLUDE]
    tar = subprocess.Popen(["tar", "czf", "-", *excl, "."], cwd=ROOT, stdout=subprocess.PIPE,
                           env={"COPYFILE_DISABLE": "1", "PATH": "/usr/bin:/bin"})
    ssh(f"mkdir -p {REMOTE} && tar xzf - -C {REMOTE} 2>/dev/null", stdin=tar.stdout)
    tar.wait()
    ssh(f"cd {REMOTE} && (command -v uv >/dev/null || pip install -q uv) && uv sync --extra wandb {a.sync_args} 2>&1 | tail -1 && "
        "uv run python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.device_count(), 'GPUs')\" && "
        "echo cpu quota: $(awk '{print $1/100000}' /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || "
        "awk '{print $1/$2}' /sys/fs/cgroup/cpu.max)")


def push_env() -> None:
    """The ``WANDB_*`` variables (environment, then the local ``.env``) into ``ENV_FILE`` over SSH's
    stdin: never on a command line, where ``ps`` would show them. With them the pod's id (RunPod
    sets ``RUNPOD_POD_ID`` for the container's first process only, not for SSH sessions) and the
    commit (git refuses the synced ``.git``: its files belong to the local user, not root)."""
    from async_az.wandb_sink import git_env, wandb_env
    env = {**wandb_env(), **git_env(), "RUNPOD_POD_ID": _state()["id"]}
    lines = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())
    subprocess.run([*_ssh_args(_state()), f"umask 077 && cat > {ENV_FILE}"], input=lines.encode(), check=True)


def cmd_run(a) -> None:
    push_env()
    # only the job goes to the background (not a `cd && job` list, whose subshell would keep the
    # SSH channel open), in its own session with every stream redirected
    ssh(f"cd {REMOTE} || exit 1; . {ENV_FILE}; "
        f"setsid nohup bash -c {json.dumps(a.command)} > run.log 2>&1 < /dev/null & echo started")


def cmd_logs(a) -> None:
    ssh(f"tail -n {a.n} {REMOTE}/run.log", check=False)


def cmd_ssh(a) -> None:
    ssh(a.command, check=False)


def cmd_get(a) -> None:
    with open(a.local, "wb") as f:
        subprocess.run([*_ssh_args(_state()), f"cat {a.remote}"], stdout=f, check=True)
    print(f"{a.remote} -> {a.local}")


def cmd_down(a) -> None:
    st = _state()
    runpod.terminate_pod(st["id"])
    STATE.unlink()
    time.sleep(3)
    cmd_status(a)


def cmd_status(a) -> None:
    pods = runpod.get_pods()
    print("pods:", [(p["id"], p["desiredStatus"], p.get("costPerHr")) for p in pods] or "none")
    me = runpod.api.graphql.run_graphql_query("{ myself { clientBalance currentSpendPerHr } }")["data"]["myself"]
    print(f"balance ${me['clientBalance']:.2f}, spending ${me['currentSpendPerHr']:.3f}/h")


def main(argv=None) -> None:
    runpod.api_key = _key()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("--gpu", default="NVIDIA A40", help="RunPod gpu type id")
    up.add_argument("--count", type=int, default=1)
    up.add_argument("--min-vcpu", type=int, default=8)
    up.add_argument("--disk", type=int, default=60, help="container disk, GB")
    up.add_argument("--image", default=IMAGE)
    up.add_argument("--name", default="az")
    up.add_argument("--wait", type=float, default=300, help="seconds to wait for SSH before terminating")
    for p in (up, sub.add_parser("sync")):
        p.add_argument("--sync-args", default="", help="extra `uv sync` arguments (e.g. --no-dev)")
    sub.add_parser("run").add_argument("command")
    sub.add_parser("logs").add_argument("-n", type=int, default=40)
    sub.add_parser("ssh").add_argument("command")
    g = sub.add_parser("get"); g.add_argument("remote"); g.add_argument("local")
    sub.add_parser("down"); sub.add_parser("status")
    a = ap.parse_args(argv)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
