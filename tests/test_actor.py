"""Step 3 of the async design: self-play coroutine, actor, inference server."""
import multiprocessing as mp

import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.actor import Actor, ActorConfig, run_actor_process
from async_az.inference import InferenceServer, run_server_process
from async_az.selfplay import game_seed, selfplay_game
from async_az.transport import LocalTransport, MPTransport
from games import make_game
from training.selfplay import play_selfplay_game

SP = dict(n_simulations=40, c=1.4, dirichlet_alpha=None, dirichlet_eps=0.25, temperature_moves=2)


def _net(game, seed=0):
    torch.manual_seed(seed)
    return make_net(game, "mlp", 32, 2)


def _same_samples(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert np.array_equal(x.obs, y.obs) and np.array_equal(x.mask, y.mask)
        assert np.array_equal(x.policy, y.policy) and x.value == y.value


def test_selfplay_coroutine_matches_serial_reference():
    g = make_game("tictactoe"); net = _net(g)
    ref, outcome, _ = play_selfplay_game(g, net, seed=11, **SP)
    gen = selfplay_game(g, seed=11, **SP)
    req = next(gen)
    try:
        while True:
            p, v = net.predict(g.encode(req), g.legal_mask(req))
            req = gen.send((p, v, 5))
    except StopIteration as done:
        rec = done.value
    _same_samples(rec.samples, ref)
    assert rec.outcome == outcome and np.all(rec.versions == 5) and rec.n_requests > 0


def _run_local(game, net, cfg, n_games, actor_seed=3, per_row=True):
    t = LocalTransport()
    ep = t.actor_endpoint(0, capacity=cfg.groups)
    server = InferenceServer(t.server_endpoint(), net, version=9, max_wait=0.0, per_row=per_row)
    records = []
    actor = Actor(game, ep, cfg, actor_seed, records.append)
    # single process: the server answers whatever is waiting exactly when the actor would block
    stats = actor.run(n_games, on_block=server.step)
    return records, stats, server


@pytest.mark.parametrize("games,groups", [(1, 1), (8, 1), (8, 2), (5, 3)])
def test_actor_games_match_serial_reference_for_any_split(games, groups):
    g = make_game("tictactoe"); net = _net(g)
    cfg = ActorConfig(games=games, groups=groups, **SP)
    records, stats, server = _run_local(g, net, cfg, n_games=10)
    assert stats.games == 10 and len(records) == 10 and stats.requests >= 1
    by_seed = {r.seed: r for r in records}
    for j in range(10):
        ref, outcome, _ = play_selfplay_game(g, net, seed=game_seed(3, j), **SP)
        rec = by_seed[game_seed(3, j)]
        _same_samples(rec.samples, ref)
        assert rec.outcome == outcome and np.all(rec.versions == 9)
    assert server.stats.states == stats.states == sum(r.n_requests for r in records)
    if games > 1:
        assert server.stats.states / server.stats.rounds > 1.0  # batching across games actually happened


def test_batched_evaluation_is_close_to_per_row():
    """predict_batch differs from predict by ~1e-8 (different kernels); the actor must still
    play well-formed games. Agreement with the serial games is high but not guaranteed."""
    g = make_game("tictactoe"); net = _net(g)
    cfg = ActorConfig(games=4, groups=2, **SP)
    records, stats, _ = _run_local(g, net, cfg, n_games=6, per_row=False)
    assert stats.games == 6
    for r in records:
        assert all(np.isclose(s.policy.sum(), 1) and s.value in (-1.0, 0.0, 1.0) for s in r.samples)
        assert len(r.samples) == len(r.versions)


def test_actor_and_server_processes_over_mp_transport(tmp_path):
    g = make_game("tictactoe"); net = _net(g)
    path = tmp_path / "net.pt"; net.save(str(path))
    ctx = mp.get_context("spawn")
    t = MPTransport(ctx)
    cfg = ActorConfig(games=4, groups=2, **SP)
    n_actors, per_actor = 2, 5
    eps = [t.actor_endpoint(i, capacity=cfg.groups) for i in range(n_actors)]
    sink, stats_q, server_stats_q, stop = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Event()
    server = ctx.Process(target=run_server_process, args=(t.server_endpoint(), str(path), stop),
                         kwargs=dict(max_wait=0.002, per_row=True, version=4, stats_queue=server_stats_q))
    actors = [ctx.Process(target=run_actor_process, args=("tictactoe", ep, cfg, 100 + i, per_actor, sink, stats_q))
              for i, ep in enumerate(eps)]
    server.start()
    for a in actors:
        a.start()
    records = [sink.get(timeout=60) for _ in range(n_actors * per_actor)]
    stats = dict(stats_q.get(timeout=30) for _ in range(n_actors))
    for a in actors:
        a.join(timeout=30)
    stop.set(); server.join(timeout=30)
    sstats = server_stats_q.get(timeout=10)
    assert sorted(stats) == [0, 1] and all(s["games"] == per_actor for s in stats.values())
    assert len({r.seed for r in records}) == n_actors * per_actor  # every game exactly once, all distinct
    assert sstats["states"] == sum(r.n_requests for r in records)
    for i in range(n_actors):  # bit-identical to the serial reference, per actor seed
        for j in range(per_actor):
            ref, outcome, _ = play_selfplay_game(g, net, seed=game_seed(100 + i, j), **SP)
            rec = next(r for r in records if r.seed == game_seed(100 + i, j))
            _same_samples(rec.samples, ref); assert rec.outcome == outcome and np.all(rec.versions == 4)


def test_server_books_blocked_wait_separately_from_io():
    """A round's time blocked for its first request is ``idle`` (starvation) whether or not one
    arrived, the rest of a non-empty round is ``io``; an empty take is counted."""
    import threading, time
    from agents.network import make_net
    from async_az.inference import InferenceServer
    from async_az.transport import LocalTransport
    g = make_game("tictactoe")
    t = LocalTransport()
    ep = t.actor_endpoint(0, capacity=2)
    server = InferenceServer(t.server_endpoint(), make_net(g, "mlp", 16, 1),
                             version=0, max_wait=0.5)
    obs, mask = g.encode(g.initial_state())[None].astype(np.uint8), g.legal_mask(g.initial_state())[None]
    with server.stats.run():
        assert server.step() == 0 and server.stats.empty == 1 and server.stats.t_idle >= 0.4
        idle0 = server.stats.t_idle
        threading.Timer(0.1, lambda: ep.post(obs, mask)).start()
        assert server.step() == 1
    assert server.stats.rounds == 1 and server.stats.t_idle - idle0 >= 0.08 and server.stats.t_io < 0.05
    assert abs(server.stats.t_total - (server.stats.t_idle + server.stats.t_io + server.stats.t_eval)) < 0.02
