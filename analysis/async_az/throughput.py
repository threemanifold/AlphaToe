"""
Self-play throughput: serial loop vs one actor (G games, K groups) with a CPU inference
server in another process. Answers "how many games per actor hide the round trip?".

    uv run python -m analysis.async_az.throughput --game ultimate --games 48 --sims 100 \
        --configs 1x1 8x2 32x2 64x2 --actors 1
    uv run python -m analysis.async_az.throughput --games 48 --configs 32x2 --actors 8 --servers 2 --no-serial
    uv run python -m analysis.async_az.throughput --steady 10 30 --configs 48x4 --actors 4 --servers 2 --no-serial

K = G posts one request per state (every game its own group).

``--steady WARMUP WINDOW``: steady-state mode. Actors play with slots always refilled; every
process emits cumulative snapshots; the numbers are differences of snapshots at the two
edges of a WINDOW-second measurement window that starts after WARMUP seconds. The ramp-up
and the ramp-down tail (slots emptying one by one, batch fill collapsing) of a fixed game
count are excluded by construction. Fixed-count mode (``--games``) is kept for the serial
comparison; its numbers include the tail. games/s and pos/s count *finished* games, so they
lag the system by one game duration: WARMUP must exceed the time one game takes under load
(many actors on a saturated server make games slow). states/s (leaf evaluations posted by the
actors) is instantaneous and does not have this problem.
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
from async_az.probe import format_probe, probe
from async_az.stats import StatsLog
from async_az.payload import Payload
from async_az.transport import MPTransport, SlotTransport, SocketTransport
from games import make_game
from training.selfplay import play_selfplay_game

PLOTS = Path(__file__).parent / "plots"


def serial(game, net, n_games, sims):
    t0 = time.time(); pos = 0
    for j in range(n_games):
        samples, _, _ = play_selfplay_game(game, net, n_simulations=sims, seed=j)
        pos += len(samples)
    return time.time() - t0, pos


def actor_run(game_name, path, n_games, sims, G, K, n_actors, n_servers, max_wait, threads, split=False,
              steady=None, transport="queue"):
    """``n_servers`` server processes share one request queue (each sees every inbox).
    ``split``: one transport per server instead, actor i on server i % n_servers (diagnostic:
    fewer writers per queue; no load balancing). ``steady=(warmup, window)``: steady-state
    mode (see the module docstring); ``n_games`` is then ignored."""
    ctx = mp.get_context("spawn")
    if transport == "socket":
        ts = [SocketTransport(n_servers)]          # one address per server; the actor balances across them
    elif transport == "slots":
        ts = [SlotTransport(n_servers, Payload.for_game(make_game(game_name), -(-G // K)))]
    else:
        ts = [MPTransport(ctx) for _ in range(n_servers if split else 1)]
    cfg = ActorConfig(n_simulations=sims, games=G, groups=K)
    eps = [ts[i % len(ts)].actor_endpoint(i, capacity=K) for i in range(n_actors)]
    sink, stats_q, sstats_q, stop = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Event()
    stop_actors = ctx.Event()            # actors stop first, while the servers still drain the request queue
    reports = ctx.Queue() if steady else None
    servers = [ctx.Process(target=run_server_process, args=(ts[j % len(ts)].server_endpoint(j), path, stop),
                           kwargs=dict(max_wait=max_wait, threads=threads, stats_queue=sstats_q,
                                       report_queue=reports, report_every=0.5, server_id=j))
               for j in range(n_servers)]
    actors = [ctx.Process(target=run_actor_process,
                          args=(game_name, ep, cfg, 1000 + i, None if steady else n_games, sink, stats_q),
                          kwargs=dict(stop_event=stop_actors, report_queue=reports, report_every=0.5))
              for i, ep in enumerate(eps)]
    t0 = time.time()
    for s in servers:
        s.start()
    for a in actors:
        a.start()
    if steady:
        return _steady(steady, t0, sink, reports, stop_actors, stop, actors, servers, stats_q, sstats_q,
                       n_actors, n_servers)
    records = [sink.get() for _ in range(n_games * n_actors)]
    stats = [stats_q.get() for _ in range(n_actors)]
    for a in actors:
        a.join()
    wall = time.time() - t0
    stop.set()
    for s in servers:
        s.join()
    ss = [sstats_q.get() for _ in servers]
    rounds = sum(x["rounds"] for x in ss)
    return dict(wall=wall, positions=sum(len(r.samples) for r in records),
                idle=sum(s["t_wait"] / s["t_total"] for _, s in stats) / n_actors,
                requests=sum(s["requests"] for _, s in stats),
                mean_batch=sum(x["states"] for x in ss) / max(rounds, 1),
                # shares of a server's life, averaged over servers
                server_eval=sum(x["t_eval"] / x["t_total"] for x in ss) / n_servers,
                server_io=sum(x["t_io"] / x["t_total"] for x in ss) / n_servers,
                server_idle=sum(x["t_idle"] / x["t_total"] for x in ss) / n_servers)


def _steady(steady, t0, sink, reports, stop_actors, stop, actors, servers, stats_q, sstats_q, n_actors, n_servers):
    import queue
    warmup, window = steady
    log = StatsLog()

    def drain_sink():
        try:
            while True:
                sink.get(block=False)                    # finished games are not needed here
        except queue.Empty:
            pass

    while time.time() - t0 < warmup + window + 0.6:     # +0.6: a snapshot at or after the right edge
        log.drain(reports, timeout=0.1)
        drain_sink()
    # Shutdown order. A process with unflushed queue puts blocks at exit until a reader takes
    # them: the actors' last requests sit in the shared request pipe (17 KB each on Ultimate, the
    # pipe holds 64 KB), so the servers must keep draining it until every actor has exited; the
    # sink and the report queue are drained here meanwhile.
    stop_actors.set()
    while any(a.is_alive() for a in actors):
        log.drain(reports, timeout=0.1)
        drain_sink()
    for a in actors:
        a.join()
    stop.set()
    for s in servers:
        s.join()
    log.drain(reports)
    drain_sink()
    for _ in actors:
        stats_q.get()
    for _ in servers:
        sstats_q.get()
    a_, b_ = t0 + warmup, t0 + warmup + window
    A, S = log.window_all("actor", a_, b_), log.window_all("server", a_, b_)
    if A is None or S is None:
        raise RuntimeError("no snapshots at the window edges; use a longer warmup")
    return dict(wall=A["dt"], positions=A["positions"], games=A["games"], states=A["states"],
                idle=A["t_wait"] / A["t_total"], requests=A["requests"],
                mean_batch=S["states"] / max(S["rounds"], 1),
                server_eval=S["t_eval"] / S["t_total"], server_io=S["t_io"] / S["t_total"],
                server_idle=S["t_idle"] / S["t_total"], steady=True,
                probe=format_probe(probe(log, a_, b_)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--games", type=int, default=12, help="games per actor (and for the serial run)")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--configs", nargs="+", default=["1x1", "8x1", "8x2", "32x2"], help="GxK")
    ap.add_argument("--actors", type=int, default=1)
    ap.add_argument("--servers", type=int, default=1, help="inference server processes sharing the request queue")
    ap.add_argument("--split", action="store_true", help="one request queue per server (actors assigned round-robin)")
    ap.add_argument("--transport", choices=["queue", "socket", "slots"], default="queue", help="see async_az.transport")
    ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--max-wait", type=float, default=0.002)
    ap.add_argument("--server-threads", type=int, default=1)
    ap.add_argument("--no-serial", action="store_true")
    ap.add_argument("--steady", nargs=2, type=float, metavar=("WARMUP", "WINDOW"),
                    help="steady-state mode: measure a WINDOW-second window after WARMUP seconds")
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
                      args.max_wait, args.server_threads, args.split, args.steady, args.transport)
        n = r["games"] if args.steady else args.games * args.actors
        rows.append(dict(config=f"G{G}xK{K} actors{args.actors} servers{args.servers}{' split' if args.split else ''}", games_per_s=n / r["wall"], **r))
        print(f"G={G:3d} K={K:3d} A={args.actors} S={args.servers}{'s' if args.split else ' '}: {n} games {r['wall']:6.1f}s  {n / r['wall']:.3f} games/s  "
              f"{r['positions'] / r['wall']:6.1f} pos/s  {r.get('states', 0) / r['wall']:7.0f} states/s  actor idle {r['idle']:.0%}  "
              f"server idle/io/eval {r['server_idle']:.0%}/{r['server_io']:.0%}/{r['server_eval']:.0%}  "
              f"mean batch {r['mean_batch']:5.1f}  requests {r['requests']}")
        if "probe" in r:
            print(r.pop("probe"))
    tag = f"steady{int(args.steady[1])}" if args.steady else f"g{args.games}"
    out = PLOTS / f"throughput_{args.game}_s{args.sims}_{tag}_a{args.actors}_srv{args.servers}{'_split' if args.split else ''}.json"
    out.write_text(json.dumps(dict(args=vars(args), rows=rows), indent=1)); print("saved", out)


if __name__ == "__main__":
    main()
