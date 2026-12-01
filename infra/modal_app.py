"""
Run any of this repo's CLIs on Modal (CPU containers), without the wrapper knowing the code.

    uv run modal run --detach infra/modal_app.py --cmd "scripts.train ultimate --iters 150 --games 100 --sims 400 --no-plot --run uttt_4"
    uv run modal run infra/modal_app.py --wait --cmd "analysis.alpha_zero.vs_mcts --game ultimate --run uttt_4 --mcts-sims 200 800"
    uv run modal app logs <app id>                                     # follow a detached run (id is printed at launch)
    uv run modal volume ls alphazero-outputs checkpoints               # what is on the volume
    uv run modal volume get alphazero-outputs checkpoints/uttt_4 ./checkpoints/   # pull results

The container runs ``python -m <module> <args>`` as a subprocess. The only contract with
the code is two environment variables: ``AZ_OUT_DIR`` (where checkpoints/ and analysis
plots are written -> the persistent volume) and ``AZ_WORKERS`` (how many cores the
container was given). Dependencies are read from pyproject.toml at image-build time;
the source packages are mounted on every run, so code changes need no rebuild.

W&B (``--wandb PROJECT`` on ``scripts.train_async``): the key in the local environment or the repo's
``.env`` reaches the container as a secret built at launch, with the commit (the container has no
``.git``); without a key the run logs offline under its run directory on the volume.

Resources are set with environment variables on the *local* side at launch time:
    MODAL_CPU=32 MODAL_MEM_GB=16 MODAL_TIMEOUT_H=12 uv run modal run --detach infra/modal_app.py --cmd "..."

Modal caps a container at 40 physical cores (``MODAL_CPU=48`` is rejected at creation, free);
``cpu`` counts physical cores, two vCPUs each, at ~$0.047 per core-hour.

GPU runs (``--gpu``) use a second image with the CUDA torch wheel and ``MODAL_GPU`` (``"T4:4"`` =
four T4s in one container). The async system assigns GPUs to processes itself through its device
map, so the whole system runs in that one container; the probe of the async system on 4 GPUs:
    MODAL_GPU=T4:4 MODAL_CPU=16 MODAL_TIMEOUT_H=0.5 uv run modal run infra/modal_app.py --gpu --wait --cmd \
      "analysis.async_az.probe run --preset large --learners 2 --servers 2 --backend nccl \
       --learner-devices cuda:0,cuda:1 --server-devices cuda:2,cuda:3 --warmup 120 --window 60 \
       --out /vol/async/probe_gpu.jsonl --out-dir /vol/async/gpu_probe_1"
    uv run modal volume get alphazero-outputs async/gpu_probe_1 ./checkpoints/gpu_probe_1   # snapshots.jsonl etc.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
PACKAGES = ["games", "agents", "training", "scripts", "analysis", "async_az"]
SKIP_DEPS = {"pygame"}                       # GUI only; nothing headless imports it
EXTRAS = ["ray", "wandb"]                    # optional-dependency groups installed too (Ray runtime, W&B)
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"   # avoid the multi-GB CUDA wheel

CPU = float(os.environ.get("MODAL_CPU", 32))
MEM_MB = int(float(os.environ.get("MODAL_MEM_GB", 16)) * 1024)
TIMEOUT_S = int(float(os.environ.get("MODAL_TIMEOUT_H", 12)) * 3600)
GPU = os.environ.get("MODAL_GPU", "T4:4")      # for --gpu runs: "<type>:<count>", one container
VOLUME_PATH = "/vol"


def _dependencies() -> list[str]:
    """Read the runtime deps from pyproject.toml. Only possible locally: Modal re-imports this
    module inside the container (to locate ``run``), where the repo file does not exist."""
    if not modal.is_local():
        return []
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    deps = project["dependencies"] + [d for g in EXTRAS for d in project["optional-dependencies"][g]]
    return [d for d in deps if d.split(">")[0].split("=")[0].split("<")[0].strip() not in SKIP_DEPS]


def _secrets() -> list[modal.Secret]:
    """W&B's key (environment or the repo's ``.env``) and the checkout's commit, as one secret built
    at launch: the container has neither ``.env`` nor ``.git``. Always exactly one secret: the container
    re-imports this module and matches a function's objects to the launch's by position, so the
    count must not depend on where it runs (the contents may: the container's placeholder is
    replaced by the launched secret)."""
    if not modal.is_local():
        return [modal.Secret.from_dict({})]
    from async_az.wandb_sink import git_env, wandb_env
    return [modal.Secret.from_dict({**wandb_env(), **git_env()})]


app = modal.App("alphazero")
volume = modal.Volume.from_name("alphazero-outputs", create_if_missing=True)
_ENV = {"MPLBACKEND": "Agg", "AZ_OUT_DIR": VOLUME_PATH, "AZ_WORKERS": str(int(CPU)), "PYTHONUNBUFFERED": "1"}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*_dependencies(), extra_index_url=CPU_TORCH_INDEX)
    .env(_ENV)
    .add_local_python_source(*PACKAGES)
)
gpu_image = (                                   # the default PyPI torch wheel on Linux is the CUDA build (nccl bundled)
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*_dependencies())
    .env(_ENV)
    .add_local_python_source(*PACKAGES)
)


def _run(cmd: str) -> int:
    argv = shlex.split(cmd)
    # the local launch baked the core count into the image; the module-level constants are local-side defaults
    shm = shutil.disk_usage("/dev/shm").total // 2 ** 20 if os.path.isdir("/dev/shm") else 0
    print(f"[modal] AZ_WORKERS={os.environ.get('AZ_WORKERS')}, AZ_OUT_DIR={os.environ.get('AZ_OUT_DIR')}, "
          f"os.cpu_count={os.cpu_count()}, /dev/shm={shm} MB  ->  python -m {' '.join(argv)}", flush=True)
    stop = threading.Event()

    def committer():  # persist partial results (checkpoints, metrics) while the job runs
        while not stop.wait(60):
            volume.commit()

    t = threading.Thread(target=committer, daemon=True)
    t.start()
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, "-m", *argv], cwd="/root")
    finally:
        stop.set()
        volume.commit()
    print(f"[modal] exit code {proc.returncode} after {(time.time() - t0) / 60:.1f} min; outputs committed to the volume",
          flush=True)
    return proc.returncode


@app.function(image=image, volumes={VOLUME_PATH: volume}, cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_S,
              secrets=_secrets())
def run(cmd: str) -> int:
    """``cmd`` = "<module> <args...>", executed as ``python -m``. Returns the exit code."""
    return _run(cmd)


@app.function(image=gpu_image, gpu=GPU, volumes={VOLUME_PATH: volume}, cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_S,
              secrets=_secrets())
def run_gpu(cmd: str) -> int:
    """The same on a GPU container (``MODAL_GPU``); the command picks the devices per process."""
    import subprocess as sp
    print("[modal] " + sp.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.replace("\n", "; "), flush=True)
    return _run(cmd)


@app.local_entrypoint()
def main(cmd: str, wait: bool = False, gpu: bool = False):
    """Starts the job and returns immediately (use ``modal run --detach``); ``--wait`` blocks and
    streams until it finishes; ``--gpu`` runs it on the GPU container. Follow a detached job
    with ``modal app logs <app id>``."""
    fn = run_gpu if gpu else run
    if wait:
        code = fn.remote(cmd)
        if code:
            raise SystemExit(code)
        return
    call = fn.spawn(cmd)
    print(f"[modal] started; follow with:  uv run modal app logs {app.app_id}   (call {call.object_id})")
