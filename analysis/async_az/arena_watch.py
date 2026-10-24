"""
Watch a running async run: every ``--every`` seconds, play the newest published version
(``<run>/params/latest``) against pure-rollout MCTS with the existing arena script and append
a row to ``<run>/arena.jsonl``. The opponent budget starts at ``--mcts-sims`` and doubles when
the score saturates (``--saturate`` or better twice in a row), so the yardstick keeps
discriminating. Two workers by default so the training run keeps its cores.

    nohup uv run python -m analysis.async_az.arena_watch --run async_uttt_1 > checkpoints/async_uttt_1.arena.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def latest_version(run: Path) -> int | None:
    f = run / "params" / "latest"
    return int(f.read_text()) if f.exists() else None


def play(run: Path, version: int, mcts_sims: int, games: int, az_sims: int, workers: int) -> dict:
    ckpt = run / "params" / f"v{version:06d}.pt"
    name = f"arena_{run.name}_v{version}_m{mcts_sims}"
    cmd = [sys.executable, "-m", "analysis.alpha_zero.vs_mcts", "--game", "ultimate", "--checkpoints", str(ckpt),
           "--mode", "az", "--az-sims", str(az_sims), "--mcts-sims", str(mcts_sims), "--games", str(games),
           "--workers", str(workers), "--name", name, "--seed", str(version)]
    t0 = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    res = json.loads((Path("analysis/alpha_zero/plots") / f"{name}.json").read_text())
    r = res["results"][0] if isinstance(res, dict) and "results" in res else res[0]
    return dict(version=version, mcts_sims=mcts_sims, games=games, az_sims=az_sims, wins=r["wins"], draws=r["draws"],
                losses=r["losses"], score=(r["wins"] - r["losses"]) / games, seconds=round(time.time() - t0),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--every", type=float, default=3600, help="seconds between measurements")
    ap.add_argument("--mcts-sims", type=int, default=1600)
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--az-sims", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--saturate", type=float, default=0.9, help="score at which the opponent budget doubles (twice in a row)")
    args = ap.parse_args(argv)
    run = Path("checkpoints") / args.run
    out = run / "arena.jsonl"
    mcts_sims, streak, last = args.mcts_sims, 0, None
    while True:
        v = latest_version(run)
        if v is None or v == last:
            time.sleep(30)
            continue
        row = play(run, v, mcts_sims, args.games, args.az_sims, args.workers)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{row['time']}  v{v:5d}  vs mcts {mcts_sims:5d}: W {row['wins']:2d} D {row['draws']:2d} L {row['losses']:2d}  "
              f"score {row['score']:+.2f}  ({row['seconds']} s)", flush=True)
        last = v
        streak = streak + 1 if row["score"] >= args.saturate else 0
        if streak >= 2:
            mcts_sims, streak = mcts_sims * 2, 0
            print(f"saturated: opponent budget -> {mcts_sims} sims", flush=True)
        time.sleep(args.every)


if __name__ == "__main__":
    main()
