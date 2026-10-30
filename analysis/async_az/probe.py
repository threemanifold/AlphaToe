"""Run the full async system on a standard configuration and probe a steady-state window, or
probe a saved snapshot log.

    uv run python -m analysis.async_az.probe run --preset small
    uv run python -m analysis.async_az.probe run --preset large --warmup 120 --window 60
    uv run python -m analysis.async_az.probe run --configs 24x2 48x4 --actors 4 --hidden 256 --layers 2
    uv run python -m analysis.async_az.probe read checkpoints/async_uttt_1/snapshots.jsonl --warmup 120 --window 60

``run`` prints the probe (see ``async_az/probe.py``) over the window that starts after the
warm-up and appends one JSON line per configuration to ``--out``, tagged with the git commit,
host and configuration: the standard data every change is compared against. games/s and pos/s
count finished games and lag by one game duration, so the warm-up must exceed a few game
durations under load; states/s is instantaneous. ``read`` does the same on a saved log, with the
window measured from the log's first snapshot.
"""
import argparse
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

from async_az.async_loop import AsyncConfig, train_async
from async_az.probe import flatten, format_probe, probe
from async_az.stats import StatsLog

COMMON = dict(game="ultimate", n_simulations=100, temperature_moves=6, batch_size=256, window_games=1500,
              replay_ratio=4.0, min_positions=1000, publish_every=20, report_every=0.5, seed=0)
PRESETS = {
    "small": dict(hidden=256, n_layers=2, actors=4, servers=1, games=48, groups=2),
    "large": dict(hidden=2048, n_layers=4, actors=4, servers=1, games=48, groups=2),
}
OUT = Path("analysis/async_az/results/probe.jsonl")


def commit_hash() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def run_one(cfg: AsyncConfig, warmup: float, window: float) -> dict:
    t_start = time.time()
    _, metrics, log = train_async(cfg, verbose=False)
    p = probe(log, t_start + warmup, t_start + warmup + window)
    if not p.kinds:
        raise RuntimeError("no snapshots in the window; lengthen --warmup/--window")
    net = f"mlp {cfg.n_layers}x{cfg.hidden}" if cfg.arch == "mlp" else f"{cfg.arch} {cfg.n_layers}x{cfg.channels}ch {cfg.norm}"
    flags = "".join(f" {k}" for k, on in (("graphs", cfg.server_graphs), ("bf16", cfg.bf16)) if on)
    print(f"{cfg.game} G={cfg.games} K={cfg.groups} A={cfg.actors} S={cfg.servers} {net}{flags}")
    print(format_probe(p), flush=True)
    return dict(commit=commit_hash(), host=platform.node(), t=time.time(), warmup=warmup, window=window,
                learner_threads=cfg.learner_threads, backend=cfg.backend, devices=cfg.devices, transport=cfg.transport,
                server_graphs=cfg.server_graphs, bf16=cfg.bf16,
                versions=len(metrics),
                **{k: getattr(cfg, k) for k in ("game", "arch", "channels", "norm", "n_simulations", "hidden", "n_layers", "batch_size", "replay_ratio",
                                                 "window_games", "publish_every", "actors", "servers", "games", "groups",
                                                 "learners")},
                **flatten(p))


def cmd_run(args) -> None:
    base = dict(COMMON)
    if args.preset:
        base.update(PRESETS[args.preset])
    for k in ("game", "arch", "channels", "norm", "temperature_moves",
              "hidden", "layers", "actors", "servers", "sims", "batch", "ratio", "learners", "publish_every"):
        v = getattr(args, k)
        if v is not None:
            base[{"layers": "n_layers", "sims": "n_simulations", "batch": "batch_size", "ratio": "replay_ratio"}.get(k, k)] = v
    configs = args.configs or [f"{base.get('games', 48)}x{base.get('groups', 2)}"]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for spec in configs:
        G, K = map(int, spec.split("x"))
        out_dir = args.out_dir or tempfile.mkdtemp(prefix="probe_")
        devices = {k: v.split(",") for k, v in (("learners", args.learner_devices), ("servers", args.server_devices)) if v}
        cfg = AsyncConfig(**{**base, "games": G, "groups": K}, max_time=args.warmup + args.window + 2.0, out_dir=out_dir, fresh=True,
                          learner_threads=args.learner_threads, backend=args.backend, devices=devices or None,
                          transport=args.transport, server_graphs=args.graphs, bf16=args.bf16)
        row = run_one(cfg, args.warmup, args.window)
        row.update(preset=args.preset, snapshots=str(Path(out_dir) / "snapshots.jsonl"))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")


def cmd_read(args) -> None:
    log = StatsLog.load(args.log)
    t_first = min(s.t for s in log.snapshots)
    p = probe(log, t_first + args.warmup, t_first + args.warmup + args.window)
    print(format_probe(p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--preset", choices=sorted(PRESETS))
    r.add_argument("--configs", nargs="*", help="GxK per actor (default: the preset's)")
    for k in ("hidden", "layers", "actors", "servers", "sims", "batch", "publish-every"):
        r.add_argument(f"--{k}", type=int)
    r.add_argument("--ratio", type=float)
    r.add_argument("--game"); r.add_argument("--arch", choices=["mlp", "conv", "resnet"])
    r.add_argument("--channels", type=int); r.add_argument("--norm", choices=["rms", "layer", "batch", "none"])
    r.add_argument("--temperature-moves", type=int)
    r.add_argument("--learners", type=int)
    r.add_argument("--transport", choices=["queue", "socket", "slots"], default="queue", help="actor <-> server carrier")
    r.add_argument("--backend", default="gloo", help="process group backend for 2+ learners (nccl on GPUs)")
    r.add_argument("--learner-devices", help="comma list, one per learner (default: cpu)")
    r.add_argument("--server-devices", help="comma list, one per server (default: cpu)")
    r.add_argument("--learner-threads", type=int, default=2)
    r.add_argument("--graphs", action="store_true", help="CUDA servers replay their forward pass as CUDA graphs")
    r.add_argument("--bf16", action="store_true", help="bf16 servers, bf16-autocast learners")
    r.add_argument("--warmup", type=float, default=120.0)
    r.add_argument("--window", type=float, default=60.0)
    r.add_argument("--out", default=str(OUT))
    r.add_argument("--out-dir", help="run directory (metrics, snapshots.jsonl, checkpoint/); default: a temp dir")
    d = sub.add_parser("read")
    d.add_argument("log")
    d.add_argument("--warmup", type=float, default=120.0)
    d.add_argument("--window", type=float, default=60.0)
    args = ap.parse_args(argv)
    (cmd_run if args.cmd == "run" else cmd_read)(args)


if __name__ == "__main__":
    main()
