"""
Self-play throughput: serial loop vs one actor (G games, K groups) with a CPU inference
server in another process. Answers "how many games per actor hide the round trip?".

    uv run python -m analysis.async_az.throughput --game ultimate --games 12 --sims 100 \
        --configs 1x1 8x1 8x2 32x2 --actors 1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch

from agents.network import make_net
from async_az.actor import ActorConfig, run_actor_process
from async_az.inference import run_server_process
from async_az.transport import MPTransport
from games import make_game
from training.selfplay import play_selfplay_game

PLOTS = Path(__file__).parent / "plots"


def serial(game, net, n_games, sims):
    t0 = time.time(); pos = 0
    for j in range(n_games):
        samples, _, _ = play_selfplay_game(game, net, n_simulations=sims, seed=j)
        pos += len(samples)
    return time.time() - t0, pos


def actor_run(game_name, path, n_games, sims, G, K, n_actors, max_wait, threads):
    ctx = mp.get_context("spawn")
    t = MPTransport(ctx)
    cfg = ActorConfig(n_simulations=sims, games=G, groups=K)
    eps = [t.actor_endpoint(i, capacity=K) for i in range(n_actors)]
    sink, stats_q, sstats_q, stop = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Event()
    server = ctx.Process(target=run_server_process, args=(t.server_endpoint(), path, stop),
                         kwargs=dict(max_wait=max_wait, threads=threads, stats_queue=sstats_q))
    actors = [ctx.Process(target=run_actor_process, args=(game_name, ep, cfg, 1000 + i, n_games, sink, stats_q))
              for i, ep in enumerate(eps)]
    t0 = time.time()
    server.start()
    for a in actors:
        a.start()
    records = [sink.get() for _ in range(n_games * n_actors)]
    stats = [stats_q.get() for _ in range(n_actors)]
    for a in actors:
        a.join()
    wall = time.time() - t0
    stop.set(); server.join()
    ss = sstats_q.get()
    return dict(wall=wall, positions=sum(len(r.samples) for r in records),
                idle=sum(s.idle_fraction for _, s in stats) / n_actors, mean_batch=ss.mean_batch,
                server_eval_frac=ss.t_eval / wall)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--games", type=int, default=12, help="games per actor (and for the serial run)")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--configs", nargs="+", default=["1x1", "8x1", "8x2", "32x2"], help="GxK")
    ap.add_argument("--actors", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--max-wait", type=float, default=0.002)
    ap.add_argument("--server-threads", type=int, default=1)
    ap.add_argument("--no-serial", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    game = make_game(args.game)
    torch.manual_seed(0); net = make_net(game, "mlp", args.hidden, args.layers)
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"_bench_{args.game}.pt"; net.save(str(path))
    rows = []
    if not args.no_serial:
        wall, pos = serial(game, net, args.games, args.sims)
        rows.append(dict(config="serial", wall=wall, positions=pos, games_per_s=args.games / wall))
        print(f"serial          : {args.games} games {wall:6.1f}s  {args.games / wall:.3f} games/s  {pos / wall:6.1f} pos/s")
    for c in args.configs:
        G, K = (int(x) for x in c.split("x"))
        r = actor_run(args.game, str(path), args.games, args.sims, G, K, args.actors, args.max_wait, args.server_threads)
        n = args.games * args.actors
        rows.append(dict(config=f"G{G}xK{K} actors{args.actors}", games_per_s=n / r["wall"], **r))
        print(f"G={G:3d} K={K} A={args.actors}: {n} games {r['wall']:6.1f}s  {n / r['wall']:.3f} games/s  "
              f"{r['positions'] / r['wall']:6.1f} pos/s  actor idle {r['idle']:.0%}  mean batch {r['mean_batch']:5.1f}  "
              f"server eval {r['server_eval_frac']:.0%}")
    out = PLOTS / f"throughput_{args.game}_s{args.sims}_g{args.games}_a{args.actors}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1)); print("saved", out)


if __name__ == "__main__":
    main()
