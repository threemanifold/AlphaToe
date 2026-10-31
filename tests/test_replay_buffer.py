"""Step 4: game-granular replay buffer and its service process."""
import multiprocessing as mp

import numpy as np
import torch

from agents.network import make_net
from async_az.channel import channel_pair
from async_az.replay_buffer import GameReplayBuffer, PrefetchSampler, ReplayClient, run_replay_process
from async_az.selfplay import GameRecord, selfplay_game
from async_az.transport import wait_until
from games import make_game
from training.buffer import ReplayBuffer


def _records(game, net, seeds, version=3):
    out = []
    for i, seed in enumerate(seeds):
        gen = selfplay_game(game, n_simulations=10, seed=seed)
        req = next(gen)
        try:
            while True:
                p, v = net.predict(game.encode(req), game.legal_mask(req))
                req = gen.send((p, v, version))
        except StopIteration as done:
            rec: GameRecord = done.value
            rec.index = i
            out.append(rec)
    return out


def _setup():
    g = make_game("tictactoe")
    torch.manual_seed(0)
    return g, make_net(g, "mlp", 16, 1)


def test_window_in_games_samples_like_window_in_iterations():
    g, net = _setup()
    per_iter, window_iters = 3, 2
    ref = ReplayBuffer(g, window=window_iters)
    buf = GameReplayBuffer(g, window=window_iters * per_iter)
    for it in range(4):
        recs = _records(g, net, seeds=[100 * it + j for j in range(per_iter)], version=it)
        ref.add_iteration([s for r in recs for s in r.samples])
        for r in recs:
            buf.add_game(r)
    assert len(ref) == len(buf) and buf.n_games == window_iters * per_iter
    for a, b in zip(ref._all(), buf._all()):
        assert np.array_equal(a, b)
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(3):
        for a, b in zip(ref.sample(8, r1), buf.sample(8, r2)):
            assert np.array_equal(a, b)
    assert set(buf.versions.tolist()) == {2, 3}          # iterations 0 and 1 evicted
    st = buf.lag_stats(current_version=4)
    assert st["window_age_max"] == 2 and 1 <= st["window_age_mean"] <= 2
    assert st["sampled_age_max"] <= 2 and buf.games_added == 12


def test_selfplay_stats_describe_the_newest_games():
    from training.buffer import Sample
    g = make_game("tictactoe")
    obs, mask = g.encode(g.initial_state()), g.legal_mask(g.initial_state())
    pol = mask / mask.sum()

    def rec(n, first):                     # n positions, value targets alternating from the first mover's result
        return GameRecord([Sample(obs, pol, mask, float(first * (-1) ** i)) for i in range(n)], first,
                          np.zeros(n, np.int64), 0, 0)

    buf = GameReplayBuffer(g, window=10, augment=False)
    assert buf.selfplay_stats() == {}
    for n, first in ((5, 1), (7, -1), (9, 0), (6, 1)):
        buf.add_game(rec(n, first))
    d = buf.selfplay_stats()
    assert d["selfplay_games"] == 4 and d["selfplay_length"] == 6.75
    assert (d["selfplay_first_win"], d["selfplay_draw"], d["selfplay_first_loss"]) == (0.5, 0.25, 0.25)
    d = buf.selfplay_stats(recent=2)                      # only the newest two
    assert d["selfplay_length"] == 7.5 and d["selfplay_first_win"] == 0.5 and d["selfplay_draw"] == 0.5
    assert buf.lag_stats(0)["selfplay_games"] == 4


def test_state_round_trip_keeps_versions():
    g, net = _setup()
    buf = GameReplayBuffer(g, window=5)
    for r in _records(g, net, seeds=[1, 2, 3], version=7):
        buf.add_game(r)
    st = buf.state()
    other = GameReplayBuffer(g, window=5)
    other.load_state(st)
    assert np.array_equal(other.versions, buf.versions) and other.n_games == 3 and len(other) == len(buf)
    assert other.games_added == 3 and other.positions_added == len(buf)


def _service(ctx, staged, window=20):
    ingest = ctx.Queue()
    a, b = channel_pair(ctx)
    proc = ctx.Process(target=run_replay_process, args=("tictactoe", window, True, 0, ingest, [b], staged))
    proc.start()
    return ingest, ReplayClient(a), proc


def test_service_staged_commit_inserts_in_index_order():
    g, net = _setup()
    recs = _records(g, net, seeds=[11, 12, 13])
    ctx = mp.get_context("spawn")
    ingest, client, proc = _service(ctx, staged=True)
    try:
        for r in reversed(recs):                 # arrive out of order
            ingest.put(r)
        fresh = client.commit(3)
        expect = np.stack([s.obs for r in recs for s in r.samples]).astype(np.float32)
        assert np.array_equal(fresh["obs"], expect) and len(fresh["outcomes"]) == 3
        info = client.info(5)
        assert info["games"] == 3 and info["positions"] == len(expect) and info["window_age_max"] == 2
        obs, pol, mask, z = client.sample(4)
        assert obs.shape[0] == 4 and obs.dtype == np.float32 and pol.shape == (4, g.action_size)
        s = PrefetchSampler(client, depth=2)
        s.plan(3)
        got = [s.sample(4) for _ in range(3)]
        assert client.pending == 0 and len(got) == 3
        st = client.state()
        assert st["block_sizes"].tolist() == [len(r.samples) for r in recs]
    finally:
        client.stop()
        proc.join(10)
    assert proc.exitcode == 0


def test_service_unstaged_inserts_on_arrival():
    g, net = _setup()
    ctx = mp.get_context("spawn")
    ingest, client, proc = _service(ctx, staged=False)
    try:
        for r in _records(g, net, seeds=[21, 22]):
            ingest.put(r)
        assert wait_until(lambda: client.info()["games"] == 2, timeout=10)
    finally:
        client.stop()
        proc.join(10)
    assert proc.exitcode == 0


def test_service_survives_a_learner_leaving_with_requests_in_flight():
    """The hard stop: the learner's prefetched requests sit in the pipe ahead of its close
    marker, so the service answers into a closed end. That is a departure, not a crash."""
    g, net = _setup()
    ctx = mp.get_context("spawn")
    ingest, client, proc = _service(ctx, staged=False)
    try:
        for r in _records(g, net, seeds=[21, 22]):
            ingest.put(r)
        assert wait_until(lambda: client.info()["games"] == 2, timeout=10)
        for _ in range(3):
            client.request(4)                             # in flight, never received
    finally:
        client.stop()
        proc.join(10)
    assert proc.exitcode == 0
