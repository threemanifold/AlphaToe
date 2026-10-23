"""Steady-state time budget of the full async system (actors, inference server(s), replay
process, trainer) per (G, K) configuration.

    uv run python -m analysis.async_az.idle_sweep --actors 4 --configs 24x2 24x4 48x4 --warmup 120 --window 60

Each configuration runs ``train_async`` for WARMUP + WINDOW seconds. Every number is a difference
of two cumulative snapshots at the edges of the window (ramp-up and drain tail excluded). For
each process kind the report gives the wall time of the window, then how that time was spent,
in seconds and as a share. Actor times are per actor (summed over actors, divided by their
count). games/s and pos/s count finished games and lag by one game duration; states/s (leaf
evaluations posted by the actors) is instantaneous, so WARMUP must exceed a few game durations
under load for the first two to be meaningful.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from async_az.async_loop import AsyncConfig, train_async


def _share(t: float, tot: float) -> str:
    return f"{t:6.1f}s {t / max(tot, 1e-9):4.0%}"


def run(cfg: AsyncConfig, warmup: float, window: float) -> dict:
    t_start = time.time()
    _, metrics, log = train_async(cfg, verbose=False)
    t0, t1 = t_start + warmup, t_start + warmup + window
    A = log.window_all("actor", t0, t1)
    S = log.window_all("server", t0, t1)
    R = log.window("replay", 0, t0, t1)
    T = log.window("trainer", 0, t0, t1)
    if not A or not S or not R:
        raise RuntimeError("no snapshots in the window; lengthen --warmup/--window")
    nA, nS = A["n"], S["n"]
    r = dict(games=cfg.games, groups=cfg.groups, actors=cfg.actors, servers=cfg.servers, window=A["dt"],
             states_per_s=A["states"] / A["dt"], positions_per_s=A["positions"] / A["dt"],
             games_per_s=A["games"] / A["dt"], requests_per_s=A["requests"] / A["dt"],
             actor=dict(total=A["t_total"] / nA, wait=A["t_wait"] / nA),
             server=dict(total=S["t_total"] / nS, eval=S["t_eval"] / nS, io=S["t_io"] / nS, idle=S["t_idle"] / nS,
                         reload=S["t_reload"] / nS, version_lag_wait=S["t_version_lag_wait"] / nS, reloads=S["reloads"] / nS,
                         rounds=S["rounds"] / nS, states=S["states"] / nS),
             replay=dict(window=R["dt"], sample=R["t_sample"], rounds=R["rounds"], positions_added=R["positions_added"],
                         games_added=R["games_added"]),
             versions=len(metrics), buffer_positions=metrics[-1].get("positions", 0))
    if T:
        r["trainer"] = dict(total=T["t_total"], wait=T["t_wait"], steps=T["steps"], batches=T["batches"])
    return r


def report(r: dict) -> str:
    a, s, rp = r["actor"], r["server"], r["replay"]
    lines = [f"G={r['games']:3d} K={r['groups']:3d} A={r['actors']} S={r['servers']}  window {r['window']:.1f}s  "
             f"{r['states_per_s']:7.0f} states/s  {r['positions_per_s']:6.1f} pos/s  {r['games_per_s']:5.2f} games/s  "
             f"{r['requests_per_s']:6.0f} req/s",
             f"  actor (each of {r['actors']}): total {a['total']:5.1f}s | work {_share(a['total'] - a['wait'], a['total'])} | "
             f"wait {_share(a['wait'], a['total'])}",
             f"  server (each of {r['servers']}): total {s['total']:5.1f}s | eval {_share(s['eval'], s['total'])} | "
             f"io {_share(s['io'], s['total'])} | idle {_share(s['idle'], s['total'])} | reload {_share(s['reload'], s['total'])} "
             f"({s['reloads']:.0f}x) | version lag {_share(s['version_lag_wait'], s['total'])} | "
             f"rounds {s['rounds']:.0f} ({s['rounds'] / max(s['total'], 1e-9):.0f}/s) batch {s['states'] / max(s['rounds'], 1):5.1f} "
             f"eval/round {1e3 * s['eval'] / max(s['rounds'], 1):.2f} ms"]
    if "trainer" in r:
        t = r["trainer"]
        lines.append(f"  trainer: total {t['total']:5.1f}s | train {_share(t['total'] - t['wait'], t['total'])} | "
                     f"wait {_share(t['wait'], t['total'])} | steps {t['steps']:.0f} ({t['steps'] / max(t['total'], 1e-9):.2f}/s) "
                     f"{1e3 * (t['total'] - t['wait']) / max(t['steps'], 1):.1f} ms/step")
    lines.append(f"  replay: window {rp['window']:5.1f}s | sampling {_share(rp['sample'], rp['window'])} | "
                 f"batches {rp['rounds']:.0f} ({1e3 * rp['sample'] / max(rp['rounds'], 1):.2f} ms each) | "
                 f"ingested {rp['games_added']:.0f} games {rp['positions_added']:.0f} positions | buffer {r['buffer_positions']} positions")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True, help="GxK per actor")
    ap.add_argument("--actors", type=int, default=1)
    ap.add_argument("--servers", type=int, default=1)
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=2048); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--min-positions", type=int, default=1000)
    ap.add_argument("--publish-every", type=int, default=20)
    ap.add_argument("--trainer-threads", type=int, default=2, help="torch threads of the trainer process")
    ap.add_argument("--warmup", type=float, default=120.0)
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--out", default="analysis/async_az/results/idle_sweep.jsonl")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.trainer_threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.configs:
        G, K = map(int, spec.split("x"))
        cfg = AsyncConfig(game=args.game, n_simulations=args.sims, temperature_moves=6, hidden=args.hidden,
                          n_layers=args.layers, batch_size=args.batch, window_games=1500, replay_ratio=args.ratio,
                          min_positions=args.min_positions, publish_every=args.publish_every,
                          max_time=args.warmup + args.window + 2.0, actors=args.actors, servers=args.servers,
                          games=G, groups=K, report_every=0.5, seed=0)
        r = run(cfg, args.warmup, args.window)
        r.update(spec=spec, sims=args.sims, hidden=args.hidden, layers=args.layers, batch=args.batch,
                 ratio=args.ratio, trainer_threads=args.trainer_threads, t=time.time())
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(report(r), flush=True)


if __name__ == "__main__":
    main()
