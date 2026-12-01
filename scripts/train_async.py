"""
Launch a real (open-ended) asynchronous AlphaZero run on this machine.

Defaults are the champion's hyperparameters (uttt_9/uttt_10: 3x512 MLP, 400 sims, batch 512,
replay ratio 15 = passes 0.5 x window 30, window 24 000 games = 1.24 M positions, 6 temperature
moves) on the laptop layout that measured ~320 positions/s (10 actors G48 K2, 2 CPU servers,
1 learner, slots transport). Output under ``checkpoints/<run>/``: ``params/vNNNNNN.pt`` (every
published version, loadable by ``PolicyValueNet.load`` and the arena scripts), ``metrics.jsonl``
(one row per publish cycle: losses, replay, self-play), ``perf.jsonl`` (the probe over the last ``--perf-window`` seconds, every
``--perf-every``), ``roles.jsonl`` (every process's host and device), ``snapshots.jsonl``, with ``--wandb PROJECT`` the same
streams in Weights & Biases (``async_az/wandb_sink.py``; ``wandb_id.txt`` keeps a resumed run in its W&B run), ``config.json``, ``checkpoint/`` (every
``--ckpt-every`` versions; the ``checkpoints/`` root follows ``AZ_OUT_DIR`` when set, so on Modal
the run lands on the volume), ``arena.jsonl`` (the arena child's rows, see ``async_az/arena.py``:
the newest version vs rollout MCTS, vs ``--arena-reference`` and vs itself ``--arena-self-gap``
versions earlier, every ``--arena-every-seconds`` or ``--arena-every-versions``, whichever
first; the same child prunes ``params/`` to the measured versions, every ``--keep-every``-th and
the last ``--keep-last``). A used run directory is refused unless ``--resume`` (continue from its
checkpoint: model, optimizer, replay window, counters, elapsed time) or ``--fresh`` (start over)
is given.

    caffeinate -i nohup uv run python -m scripts.train_async --run async_uttt_3 \
        --arena-reference checkpoints/uttt_10/iter_200.pt --arena-self-gap 300 > checkpoints/async_uttt_3.log 2>&1 &

On a Modal GPU container (``infra/modal_app.py --gpu``; one GPU per process through the device flags):

    MODAL_GPU=T4:2 MODAL_CPU=16 MODAL_TIMEOUT_H=0.25 uv run modal run infra/modal_app.py --gpu --wait --cmd \
      "scripts.train_async --run gpu_resume_1 --actors 12 --servers 1 --learner-devices cuda:0 --server-devices cuda:1 \
       --max-time 240 --arena-reference /vol/checkpoints/uttt_10/iter_200.pt ..."      # then again with --resume

Stop: ``pkill -TERM -f scripts.train_async`` (once). The run finishes its current cycle (~10 s at
these settings), publishes, writes ``checkpoint/`` and exits cleanly with its children; the
spawned workers do not match that pattern and must not be killed separately. A second SIGTERM
stops at once without the checkpoint. The per-cycle log line is flushed, so the ``.log`` file
is current.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from async_az.arena import ArenaConfig
from async_az.async_loop import AsyncConfig, train_async
from async_az.tracking import TrackingConfig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (directory under checkpoints/)")
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--arch", default="mlp", choices=["mlp", "conv", "resnet"])
    ap.add_argument("--hidden", type=int, default=512, help="mlp width")
    ap.add_argument("--layers", type=int, default=3, help="mlp / conv depth, resnet blocks")
    ap.add_argument("--channels", type=int, default=64, help="conv / resnet width")
    ap.add_argument("--norm", default=None, choices=["rms", "layer", "batch", "none"],
                    help="normalization (default: none for mlp, rms for resnet)")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--temperature-moves", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=None, help="Dirichlet alpha of the root noise (default 10/action_size)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ratio", type=float, default=15.0, help="samples consumed per position generated")
    ap.add_argument("--window-games", type=int, default=24000)
    ap.add_argument("--min-positions", type=int, default=10000, help="the learner waits for this many positions first")
    ap.add_argument("--publish-every", type=int, default=100, help="gradient steps per published version")
    ap.add_argument("--ckpt-every", type=int, default=180, help="versions per checkpoint (buffer included: ~1 GB at the full window)")
    ap.add_argument("--actors", type=int, default=10); ap.add_argument("--servers", type=int, default=2)
    ap.add_argument("--games", type=int, default=48); ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--learner-threads", type=int, default=2)
    ap.add_argument("--learner-devices", default=None, help="comma list, one per learner (default cpu); e.g. cuda:0")
    ap.add_argument("--server-devices", default=None, help="comma list, one per server (default cpu); e.g. cuda:1,cuda:2")
    ap.add_argument("--learners", type=int, default=1)
    ap.add_argument("--graphs", action="store_true", help="CUDA servers replay their forward pass as CUDA graphs")
    ap.add_argument("--bf16", action="store_true", help="bf16 servers, bf16-autocast learners")
    ap.add_argument("--transport", default="slots", choices=["queue", "socket", "slots"],
                    help="actor <-> server carrier (both runtimes; under ray, queue is the Ray queue, socket/slots are TCP)")
    ap.add_argument("--runtime", default="mp", choices=["mp", "ray"],
                    help="process runtime: multiprocessing (reference) or Ray, local to this machine unless RAY_ADDRESS is set")
    ap.add_argument("--stateful-node", default=None,
                    help="ray, several nodes: custom resource of the node holding the run directory; learners, replay, "
                         "servers and arena are pinned there, actors go elsewhere")
    ap.add_argument("--server-node", default=None,
                    help="ray, several nodes: custom resource the servers are pinned to instead of the stateful node "
                         "(the run directory must then be on shared storage)")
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
    g = ap.add_argument_group("reporting (not part of the run's config: may change on resume)")
    g.add_argument("--perf-every", type=float, default=30.0, help="seconds between rows of perf.jsonl")
    g.add_argument("--perf-window", type=float, default=60.0, help="the probe window of each perf row, in seconds")
    g.add_argument("--wandb", default=None, metavar="PROJECT",
                   help="also log to this W&B project (key: WANDB_API_KEY, or WANDB_* in the repo's .env; none: offline)")
    g.add_argument("--wandb-entity", default=None)
    g.add_argument("--wandb-group", default=None, help="default: the game")
    g.add_argument("--wandb-tags", default="", help="comma list, added to game, arch, provider and runtime")
    ap.add_argument("--resume", action="store_true", help="continue the run in checkpoints/<run> from its checkpoint")
    ap.add_argument("--fresh", action="store_true", help="start over in a used checkpoints/<run>")
    args = ap.parse_args(argv)
    out_dir = Path(os.environ.get("AZ_OUT_DIR", ".")) / "checkpoints" / args.run
    devices = None
    if args.learner_devices or args.server_devices:
        devices = {"learners": (args.learner_devices or ",".join(["cpu"] * args.learners)).split(","),
                   "servers": (args.server_devices or ",".join(["cpu"] * args.servers)).split(",")}
    arena = ArenaConfig(every_seconds=args.arena_every_seconds, every_versions=args.arena_every_versions,
                        games=args.arena_games, az_sims=args.arena_az_sims, mcts_sims=args.arena_mcts_sims,
                        reference=args.arena_reference, self_gap=args.arena_self_gap, temp_moves=args.temperature_moves,
                        workers=args.arena_workers, keep_every=args.keep_every, keep_last=args.keep_last)
    cfg = AsyncConfig(game=args.game, n_simulations=args.sims, temperature_moves=args.temperature_moves,
                      dirichlet_alpha=args.alpha,
                      window_games=args.window_games, replay_ratio=args.ratio, min_positions=args.min_positions,
                      batch_size=args.batch, lr=args.lr, arch=args.arch, hidden=args.hidden, n_layers=args.layers,
                      channels=args.channels, norm=args.norm,
                      publish_every=args.publish_every, max_time=args.max_time, ckpt_every=args.ckpt_every,
                      learner_threads=args.learner_threads, learners=args.learners, devices=devices,
                      actors=args.actors, servers=args.servers, server_graphs=args.graphs, bf16=args.bf16,
                      games=args.games, groups=args.groups, transport=args.transport, runtime=args.runtime, stateful_node=args.stateful_node, server_node=args.server_node, report_every=5.0,
                      seed=args.seed, out_dir=str(out_dir), resume=args.resume, fresh=args.fresh, arena=arena)
    print(f"run {args.run} -> {out_dir}")
    if args.wandb:
        from async_az.wandb_sink import load_dotenv
        load_dotenv()
    tracking = TrackingConfig(perf_every=args.perf_every, perf_window=args.perf_window, wandb_project=args.wandb,
                              wandb_entity=args.wandb_entity, wandb_group=args.wandb_group,
                              wandb_tags=tuple(t for t in args.wandb_tags.split(",") if t))
    train_async(cfg, tracking=tracking)


if __name__ == "__main__":
    main()
