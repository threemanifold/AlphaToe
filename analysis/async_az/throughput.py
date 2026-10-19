"""
Self-play throughput: serial loop vs one actor (G games, K groups) with a CPU inference
server in another process. Answers "how many games per actor hide the round trip?".

    uv run python -m analysis.async_az.throughput --game ultimate --games 48 --sims 100 \
        --configs 1x1 8x2 32x2 64x2 --actors 1
    uv run python -m analysis.async_az.throughput --games 48 --configs 32x2 --actors 8 --servers 2 --no-serial

K = G posts one request per state (every game its own group).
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


def actor_run(game_name, path, n_games, sims, G, K, n_actors, n_servers, max_wait, threads, split=False):
    """``n_servers`` server processes share one request queue (each sees every inbox).
    ``split``: one transport per server instead, actor i on server i % n_servers (diagnostic:
    fewer writers per queue; no load balancing)."""
    ctx = mp.get_context("spawn")
    ts = [MPTransport(ctx) for _ in range(n_servers if split else 1)]
    cfg = ActorConfig(n_simulations=sims, games=G, groups=K)
    eps = [ts[i % len(ts)].actor_endpoint(i, capacity=K) for i in range(n_actors)]
    sink, stats_q, sstats_q, stop = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Event()
    servers = [ctx.Process(target=run_server_process, args=(ts[j % len(ts)].server_endpoint(), path, stop),
                           kwargs=dict(max_wait=max_wait, threads=threads, stats_queue=sstats_q))
               for j in range(n_servers)]
    actors = [ctx.Process(target=run_actor_process, args=(game_name, ep, cfg, 1000 + i, n_games, sink, stats_q))
              for i, ep in enumerate(eps)]
    t0 = time.time()
    for s in servers:
        s.start()
    for a in actors:
        a.start()
    records = [sink.get() for _ in range(n_games * n_actors)]
    stats = [stats_q.get() for _ in range(n_actors)]
    for a in actors:
        a.join()
    wall = time.time() - t0
    stop.set()
    for s in servers:
        s.join()
    ss = [sstats_q.get() for _ in servers]
    rounds = sum(x.rounds for x in ss)
    return dict(wall=wall, positions=sum(len(r.samples) for r in records),
                idle=sum(s.idle_fraction for _, s in stats) / n_actors,
                requests=sum(s.requests for _, s in stats),
                mean_batch=sum(x.states for x in ss) / max(rounds, 1),
                # shares of a server's life, averaged over servers
                server_eval=sum(x.t_eval / x.t_total for x in ss) / n_servers,
                server_io=sum(x.t_io / x.t_total for x in ss) / n_servers,
                server_idle=sum(x.t_idle / x.t_total for x in ss) / n_servers)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--games", type=int, default=12, help="games per actor (and for the serial run)")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--configs", nargs="+", default=["1x1", "8x1", "8x2", "32x2"], help="GxK")
    ap.add_argument("--actors", type=int, default=1)
    ap.add_argument("--servers", type=int, default=1, help="inference server processes sharing the request queue")
    ap.add_argument("--split", action="store_true", help="one request queue per server (actors assigned round-robin)")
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
        r = actor_run(args.game, str(path), args.games, args.sims, G, K, args.actors, args.servers,
                      args.max_wait, args.server_threads, args.split)
        n = args.games * args.actors
        rows.append(dict(config=f"G{G}xK{K} actors{args.actors} servers{args.servers}{' split' if args.split else ''}", games_per_s=n / r["wall"], **r))
        print(f"G={G:3d} K={K:3d} A={args.actors} S={args.servers}{'s' if args.split else ' '}: {n} games {r['wall']:6.1f}s  {n / r['wall']:.3f} games/s  "
              f"{r['positions'] / r['wall']:6.1f} pos/s  actor idle {r['idle']:.0%}  "
              f"server idle/io/eval {r['server_idle']:.0%}/{r['server_io']:.0%}/{r['server_eval']:.0%}  "
              f"mean batch {r['mean_batch']:5.1f}  requests {r['requests']}")
    out = PLOTS / f"throughput_{args.game}_s{args.sims}_g{args.games}_a{args.actors}_srv{args.servers}{'_split' if args.split else ''}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1)); print("saved", out)


if __name__ == "__main__":
    main()
