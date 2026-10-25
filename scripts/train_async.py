"""
Launch a real (open-ended) asynchronous AlphaZero run on this machine.

Defaults are the champion's hyperparameters (uttt_9/uttt_10: 3x512 MLP, 400 sims, batch 512,
replay ratio 15 = passes 0.5 x window 30, window 24 000 games = 1.24 M positions, 6 temperature
moves) on the laptop layout that measured ~320 positions/s (10 actors G48 K2, 2 CPU servers,
1 learner, slots transport). Output under ``checkpoints/<run>/``: ``params/vNNNNNN.pt`` (every
published version, loadable by ``PolicyValueNet.load`` and the arena scripts), ``metrics.json``
(one row per publish cycle), ``snapshots.jsonl``, ``config.json``, ``checkpoint/`` (every
``--ckpt-every`` versions), ``arena.jsonl`` (the arena child's rows, see ``async_az/arena.py``:
the newest version vs rollout MCTS, vs ``--arena-reference`` and vs itself ``--arena-self-gap``
versions earlier, every ``--arena-every-seconds`` or ``--arena-every-versions``, whichever
first; the same child prunes ``params/`` to the measured versions, every ``--keep-every``-th and
the last ``--keep-last``). A used run directory is refused unless ``--resume`` (continue from its
checkpoint: model, optimizer, replay window, counters, elapsed time) or ``--fresh`` (start over)
is given.

    caffeinate -i nohup uv run python -m scripts.train_async --run async_uttt_3 \
        --arena-reference checkpoints/uttt_10/iter_200.pt --arena-self-gap 300 > checkpoints/async_uttt_3.log 2>&1 &

Stop: ``pkill -TERM -f scripts.train_async`` (once). The run finishes its current cycle (~10 s at
these settings), publishes, writes ``checkpoint/`` and exits cleanly with its children; the
spawned workers do not match that pattern and must not be killed separately. A second SIGTERM
stops at once without the checkpoint. The per-cycle log line is flushed, so the ``.log`` file
is current.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from async_az.arena import ArenaConfig
from async_az.async_loop import AsyncConfig, train_async


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (directory under checkpoints/)")
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--temperature-moves", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ratio", type=float, default=15.0, help="samples consumed per position generated")
    ap.add_argument("--window-games", type=int, default=24000)
    ap.add_argument("--publish-every", type=int, default=100, help="gradient steps per published version")
    ap.add_argument("--ckpt-every", type=int, default=180, help="versions per checkpoint (buffer included: ~1 GB at the full window)")
    ap.add_argument("--actors", type=int, default=10); ap.add_argument("--servers", type=int, default=2)
    ap.add_argument("--games", type=int, default=48); ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--learner-threads", type=int, default=2)
    ap.add_argument("--transport", default="slots", choices=["queue", "socket", "slots"])
    ap.add_argument("--max-time", type=float, default=7 * 24 * 3600, help="seconds (default: a week, i.e. until stopped)")
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("arena and pruning (one child process; --arena-every-* both 0: no measurements)")
    g.add_argument("--arena-every-seconds", type=float, default=3600)
    g.add_argument("--arena-every-versions", type=int, default=0)
    g.add_argument("--arena-games", type=int, default=50); g.add_argument("--arena-az-sims", type=int, default=400)
    g.add_argument("--arena-mcts-sims", type=int, default=1600, help="rollout-MCTS opponent (doubles on saturation); 0: none")
    g.add_argument("--arena-reference", default=None, help="checkpoint .pt to play head-to-head (e.g. the previous champion)")
    g.add_argument("--arena-self-gap", type=int, default=0, help="head-to-head vs the newest measured version this much older")
    g.add_argument("--arena-workers", type=int, default=2)
    g.add_argument("--keep-every", type=int, default=100, help="prune params/ to every Nth version (+ measured + last); 0: keep all")
    g.add_argument("--keep-last", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="continue the run in checkpoints/<run> from its checkpoint")
    ap.add_argument("--fresh", action="store_true", help="start over in a used checkpoints/<run>")
    args = ap.parse_args(argv)
    out_dir = Path("checkpoints") / args.run
    arena = ArenaConfig(every_seconds=args.arena_every_seconds, every_versions=args.arena_every_versions,
                        games=args.arena_games, az_sims=args.arena_az_sims, mcts_sims=args.arena_mcts_sims,
                        reference=args.arena_reference, self_gap=args.arena_self_gap, temp_moves=args.temperature_moves,
                        workers=args.arena_workers, keep_every=args.keep_every, keep_last=args.keep_last)
    cfg = AsyncConfig(game=args.game, n_simulations=args.sims, temperature_moves=args.temperature_moves,
                      window_games=args.window_games, replay_ratio=args.ratio, min_positions=10000,
                      batch_size=args.batch, lr=args.lr, hidden=args.hidden, n_layers=args.layers,
                      publish_every=args.publish_every, max_time=args.max_time, ckpt_every=args.ckpt_every,
                      learner_threads=args.learner_threads, actors=args.actors, servers=args.servers,
                      games=args.games, groups=args.groups, transport=args.transport, report_every=5.0,
                      seed=args.seed, out_dir=str(out_dir), resume=args.resume, fresh=args.fresh, arena=arena)
    print(f"run {args.run} -> {out_dir}")
    train_async(cfg)


if __name__ == "__main__":
    main()
