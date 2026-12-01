"""
The two runtimes side by side (step 7 of ``docs/ray_plan.md``): the same configuration run on
``mp`` (processes) and on ``ray`` (actors, Ray primitives), the probe's gauges averaged over the
published versions. Per link the Ray cost shows up as: actor idle (waiting for answers: the
request path), server io (the server's side of the same path: take and reply through the
transport), trainer idle (waiting for batches: the budget, i.e. generation speed, plus the
learner <-> replay channel), ms per replay batch (the sampling itself, no link).

    small   tictactoe, mlp 64x2, 25 sims: ~0.3 ms of compute per server round, the link dominates
    large   othello6, resnet 4x64, 60 sims: tens of ms per round, the link is a small share

    uv run python -m analysis.async_az.runtime_compare --secs 40 [--configs small large] [--runtimes mp ray] \\
        [--transports slots queue]      # the link decision: slots under Ray (TCP, Ray off the hot path) vs the Ray queue

Rows are appended as JSON lines to ``results/runtime_compare.jsonl`` and printed as a table.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from async_az.async_loop import AsyncConfig, train_async

COMMON = dict(replay_ratio=2.0, publish_every=50, actors=4, servers=1, games=16, groups=2, report_every=1.0)
CONFIGS = {
    "small": dict(game="tictactoe", arch="mlp", hidden=64, n_layers=2, n_simulations=25, batch_size=64,
                  window_games=400, min_positions=200),
    "large": dict(game="othello6", arch="resnet", channels=64, n_layers=4, n_simulations=60, batch_size=64,
                  window_games=200, min_positions=200),
}
KEYS = ("states_per_s", "requests_per_s", "games_per_s", "actor_idle", "server_idle", "server_io", "server_eval",
        "trainer_idle", "ms_per_step", "ms_per_batch")


def run(name: str, runtime: str, transport: str, secs: float) -> dict:
    out = tempfile.mkdtemp(prefix=f"rtcmp_{name}_{runtime}_{transport}_")
    cfg = AsyncConfig(**COMMON, **CONFIGS[name], max_time=secs, out_dir=out, runtime=runtime, transport=transport)
    t = time.perf_counter()
    _, m, _ = train_async(cfg, verbose=False)
    wall = time.perf_counter() - t
    rows = m[2:] or m                                        # skip the warm-up versions
    d = {"config": name, "runtime": runtime, "transport": transport, "secs": secs, "wall": round(wall, 1), "versions": len(m),
         "bottleneck": rows[-1].get("bottleneck") if rows else None}
    for k in KEYS:
        vals = [r[k] for r in rows if k in r]
        d[k] = statistics.mean(vals) if vals else None
    return d


def table(rows: list[dict]) -> str:
    cols = ["config", "runtime", "transport", "versions", "states_per_s", "requests_per_s", "games_per_s", "actor_idle",
            "server_idle", "server_io", "trainer_idle", "ms_per_step", "ms_per_batch", "bottleneck"]
    fmt = {"states_per_s": "{:.0f}", "requests_per_s": "{:.0f}", "games_per_s": "{:.2f}", "actor_idle": "{:.0%}",
           "server_idle": "{:.0%}", "server_io": "{:.0%}", "trainer_idle": "{:.0%}", "ms_per_step": "{:.1f}",
           "ms_per_batch": "{:.2f}"}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) if r.get(c) is not None else "-" for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=40.0)
    ap.add_argument("--configs", nargs="+", default=["small", "large"], choices=list(CONFIGS))
    ap.add_argument("--runtimes", nargs="+", default=["mp", "ray"])
    ap.add_argument("--transports", nargs="+", default=["queue"], choices=["queue", "socket", "slots"])
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "runtime_compare.jsonl"))
    args = ap.parse_args(argv)
    rows = []
    import itertools
    for name, runtime, transport in itertools.product(args.configs, args.runtimes, args.transports):
        r = run(name, runtime, transport, args.secs)
        r["date"] = time.strftime("%Y-%m-%d")
        rows.append(r)
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{name}/{runtime}/{transport}: {r['versions']} versions, {r['states_per_s'] or 0:.0f} states/s", flush=True)
    print()
    print(table(rows))


if __name__ == "__main__":
    main()
