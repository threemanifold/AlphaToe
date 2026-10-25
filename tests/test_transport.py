"""Step 2 of the async design: protocol + transport (async_az/transport.py)."""
import numpy as np
import pytest

from agents import MCTS, Node, UniformEvaluator
from async_az.payload import HEADER_BYTES, Payload
from async_az.transport import (InboxFull, LocalTransport, MPTransport, Response, SlotTransport, SocketTransport,
                                serve_once)
from games import make_game


def _uniform_batch(obs, mask):
    m = mask.astype(np.float32)
    return m / m.sum(axis=1, keepdims=True), np.zeros(len(obs), dtype=np.float32)


def test_local_roundtrip_routes_and_orders_per_actor():
    t = LocalTransport()
    a0, a1 = t.actor_endpoint(0), t.actor_endpoint(1)
    server = t.server_endpoint()
    for k in range(3):
        a0.post(np.full((2, 4), 0 + 10 * k, np.uint8), np.ones((2, 5), bool))
        a1.post(np.full((1, 4), 1 + 10 * k, np.uint8), np.ones((1, 5), bool))
    assert a0.in_flight == 3 and a1.in_flight == 3
    reqs = server.take()
    assert [(r.actor_id, r.request_id, r.n) for r in reqs] == [(0, 0, 2), (1, 0, 1), (0, 1, 2), (1, 1, 1), (0, 2, 2), (1, 2, 1)]
    # answer by hand (take() already emptied the queue): echo obs[:, 0] as the value to check routing
    server.reply([Response(q.actor_id, q.request_id, np.zeros((q.n, 5), np.float32), q.obs[:, 0].astype(np.float32), 7)
                  for q in reqs])
    r0, r1 = a0.drain(), a1.drain()
    assert [r.request_id for r in r0] == [0, 1, 2] and [r.request_id for r in r1] == [0, 1, 2]
    assert [float(r.values[0]) for r in r0] == [0, 10, 20] and [float(r.values[0]) for r in r1] == [1, 11, 21]
    assert all(r.version == 7 for r in r0 + r1)
    assert a0.in_flight == 0 and a1.in_flight == 0 and a0.drain() == []


def test_capacity_is_backpressure():
    t = LocalTransport()
    a = t.actor_endpoint(0, capacity=2)
    server = t.server_endpoint()
    a.post(np.zeros((1, 3)), np.ones((1, 2), bool)); a.post(np.zeros((1, 3)), np.ones((1, 2), bool))
    with pytest.raises(InboxFull):
        a.post(np.zeros((1, 3)), np.ones((1, 2), bool))
    assert serve_once(server, _uniform_batch, version=1) == 2
    assert len(a.wait(timeout=1.0)) == 2
    a.post(np.zeros((1, 3)), np.ones((1, 2), bool))  # room again


def test_server_take_waits_bounded_and_returns_empty():
    t = LocalTransport()
    t.actor_endpoint(0)
    server = t.server_endpoint()
    import time
    t0 = time.time()
    assert server.take(max_wait=0.05) == []
    assert time.time() - t0 < 1.0
    assert serve_once(server, _uniform_batch, version=1, max_wait=0.01) == 0


def test_serve_once_splits_a_mixed_batch_correctly():
    t = LocalTransport()
    a0, a1 = t.actor_endpoint(0), t.actor_endpoint(1)
    server = t.server_endpoint()
    a0.post(np.full((3, 2), 1.0), np.array([[1, 0, 1]] * 3, bool))
    a1.post(np.full((2, 2), 2.0), np.array([[0, 1, 1]] * 2, bool))
    assert serve_once(server, lambda o, m: (_uniform_batch(o, m)[0], o[:, 0]), version=3) == 5
    (r0,), (r1,) = a0.drain(), a1.drain()
    assert r0.priors.shape == (3, 3) and np.allclose(r0.priors, [[0.5, 0, 0.5]] * 3) and np.all(r0.values == 1)
    assert r1.priors.shape == (2, 3) and np.allclose(r1.priors, [[0, 0.5, 0.5]] * 2) and np.all(r1.values == 2)


# --------------------------------------------------------------------- the actor pattern

def _run_actor_pattern(endpoint, game, starts, n_sims, seeds, server_rounds):
    """G searches driven through a transport endpoint: post all pending leaves as ONE request
    per round, call ``server_rounds()`` to let the server answer, resume the games."""
    searches = {i: MCTS(game, UniformEvaluator(), dirichlet_alpha=0.3, seed=sd) for i, sd in enumerate(seeds)}
    gens = {i: searches[i].search(Node(s, 1.0), n_sims) for i, s in enumerate(starts)}
    pending = {i: next(g) for i, g in gens.items()}
    roots, rounds = {}, 0
    while pending:
        rounds += 1
        ids = list(pending)
        obs = np.stack([game.encode(pending[i]) for i in ids])
        mask = np.stack([game.legal_mask(pending[i]) for i in ids])
        endpoint.post(obs, mask)
        server_rounds()
        (resp,) = endpoint.wait(timeout=5.0)
        pending = {}
        for k, i in enumerate(ids):
            try:
                pending[i] = gens[i].send((resp.priors[k], float(resp.values[k])))
            except StopIteration as done:
                roots[i] = done.value
    return searches, roots, rounds


def test_actor_pattern_through_local_transport_matches_serial():
    g = make_game("tictactoe")
    starts = [g.initial_state(), g.play(g.initial_state(), [4]), g.play(g.initial_state(), [0, 4]),
              g.play(g.initial_state(), [0, 4, 8])]
    seeds = list(range(len(starts)))
    serial = [MCTS(g, UniformEvaluator(), dirichlet_alpha=0.3, seed=sd).run(Node(s, 1.0), 120) for sd, s in zip(seeds, starts)]
    t = LocalTransport()
    ep = t.actor_endpoint(0)
    server = t.server_endpoint()
    searches, roots, rounds = _run_actor_pattern(ep, g, starts, 120, seeds, lambda: serve_once(server, _uniform_batch, version=1))
    assert rounds > 1 and ep.in_flight == 0
    for i in roots:
        a, b = searches[i].root_info(serial[i]), searches[i].root_info(roots[i])
        assert np.array_equal(a["visits"], b["visits"]), i
        assert np.allclose(a["q"], b["q"], equal_nan=True), i


# --------------------------------------------------------------------- multiprocessing

def _actor_proc(endpoint, n_requests, done_q):
    """Child: post n requests whose obs encode (actor, k); check every answer echoes them."""
    ok = True
    for k in range(n_requests):
        obs = np.full((2, 3), endpoint.actor_id * 100 + k, dtype=np.float32)
        endpoint.post(obs, np.ones((2, 4), bool))
        resp = endpoint.wait(timeout=10.0)
        ok &= len(resp) == 1 and resp[0].request_id == k and np.all(resp[0].values == endpoint.actor_id * 100 + k)
    done_q.put((endpoint.actor_id, ok))


def test_mp_transport_roundtrip_with_actor_processes():
    ctx = __import__("multiprocessing").get_context("spawn")
    t = MPTransport(ctx)
    n_actors, n_requests = 3, 5
    eps = [t.actor_endpoint(i, capacity=4) for i in range(n_actors)]
    server = t.server_endpoint()
    done_q = ctx.Queue()
    procs = [ctx.Process(target=_actor_proc, args=(ep, n_requests, done_q)) for ep in eps]
    for p in procs:
        p.start()
    served, results = 0, {}
    while len(results) < n_actors:
        served += serve_once(server, lambda o, m: (_uniform_batch(o, m)[0], o[:, 0]), version=1, max_wait=0.05)
        while True:
            try:
                aid, ok = done_q.get(block=False); results[aid] = ok
            except Exception:
                break
    for p in procs:
        p.join(timeout=10)
    assert served == n_actors * n_requests * 2
    assert results == {i: True for i in range(n_actors)}


def _pair_transport(kind, n_servers, obs_shape, action_size, max_states, obs_dtype="uint8"):
    """Step 2 (pickled) or step 3 (slot layout) over the same connections."""
    if kind == "socket":
        return SocketTransport(n_servers)
    return SlotTransport(n_servers, Payload(obs_shape, action_size, max_states, obs_dtype))


@pytest.mark.parametrize("kind", ["socket", "slots"])
def test_socket_transport_roundtrip_with_actor_processes(kind):
    """Step 2: per-pair connections; two servers in this process, three actors in their own."""
    ctx = __import__("multiprocessing").get_context("spawn")
    t = _pair_transport(kind, 2, (3,), 4, 2, "float32")       # _actor_proc echoes values > 255
    n_actors, n_requests = 3, 5
    eps = [t.actor_endpoint(i, capacity=4) for i in range(n_actors)]
    servers = [t.server_endpoint(0), t.server_endpoint(1)]
    done_q = ctx.Queue()
    procs = [ctx.Process(target=_actor_proc, args=(ep, n_requests, done_q)) for ep in eps]
    for p in procs:
        p.start()
    served, results = 0, {}
    while len(results) < n_actors:
        for srv in servers:
            served += serve_once(srv, lambda o, m: (_uniform_batch(o, m)[0], o[:, 0]), version=1, max_wait=0.02)
        while True:
            try:
                aid, ok = done_q.get(block=False); results[aid] = ok
            except Exception:
                break
    for p in procs:
        p.join(timeout=10)
    assert served == n_actors * n_requests * 2
    assert results == {i: True for i in range(n_actors)}
    assert all(s.actors == [0, 1, 2] for s in servers)      # every actor connected to every server
    for s in servers:
        s.close()
    t.close()


@pytest.mark.parametrize("kind", ["socket", "slots"])
def test_socket_actor_posts_to_the_least_loaded_server(kind):
    t = _pair_transport(kind, 2, (3,), 4, 2)
    servers = [t.server_endpoint(0), t.server_endpoint(1)]
    for s in servers:
        s.take(max_wait=0)                                   # bind before the actor connects
    ep = t.actor_endpoint(7, capacity=8)
    obs, mask = np.zeros((2, 3), np.uint8), np.ones((2, 4), bool)
    r0, r1 = ep.post(obs, mask), ep.post(obs, mask)
    assert ep.load == [1, 1]                                 # round-robin while tied
    for s in servers:
        s.take(max_wait=0.05)                                # accepts the connection (handshake)
    reqs0 = servers[0].take(max_wait=0.05)
    assert [r.request_id for r in reqs0] == [r0] and servers[0].actors == [7]
    servers[0].reply([Response(7, r0, np.zeros((2, 4), np.float32), np.zeros(2, np.float32), 1)])
    assert [r.request_id for r in ep.wait(timeout=1.0)] == [r0] and ep.load == [0, 1]
    assert ep.post(obs, mask) == 2 and ep.load == [1, 1]     # the idle server gets the next one
    assert ep.in_flight == 2
    ep.close()
    for s in servers:
        s.close()
    t.close()


@pytest.mark.parametrize("kind", ["socket", "slots"])
def test_socket_server_drops_an_actor_that_left(kind):
    t = _pair_transport(kind, 1, (2,), 4, 1)
    srv = t.server_endpoint(0)
    srv.take(max_wait=0)
    ep = t.actor_endpoint(3, capacity=4)
    rid = ep.post(np.zeros((1, 2), np.uint8), np.ones((1, 4), bool))
    srv.take(max_wait=0.05)                                      # accept
    assert [r.request_id for r in srv.take(max_wait=0.05)] == [rid] and srv.actors == [3]
    srv.reply([Response(3, rid, np.zeros((1, 4), np.float32), np.zeros(1, np.float32), 1)])
    ep.close()                                                   # leaves with the response unread
    for _ in range(20):
        srv.take(max_wait=0.02)
        if not srv.actors:
            break
    assert srv.actors == []
    srv.close()
    t.close()


# --------------------------------------------------------------------- step 3: the slot layout

def test_payload_layout_roundtrip_sizes_and_views():
    p = Payload((5, 9, 9), 81, 24)
    assert (p.obs_row, p.mask_row) == (405, 81)
    assert p.request_bytes == HEADER_BYTES + 24 * (405 + 81) and p.response_bytes == HEADER_BYTES + 24 * 82 * 4
    buf = bytearray(p.request_bytes)
    obs = np.random.default_rng(0).integers(0, 2, (5, 5, 9, 9)).astype(np.uint8)
    mask = np.random.default_rng(1).random((5, 81)) > 0.5
    msg = p.pack_request(buf, actor_id=3, request_id=17, slot=1, obs=obs, mask=mask)
    assert len(msg) == p.request_size(5) == HEADER_BYTES + 5 * 486
    a, rid, n, slot, o, m = p.unpack_request(buf)
    assert (a, rid, n, slot) == (3, 17, 5, 1) and np.array_equal(o, obs) and np.array_equal(m, mask)
    assert o.base is not None and not o.flags.owndata            # a view into buf, not a copy
    buf[HEADER_BYTES] ^= 1                                         # ... so a write to the buffer shows through it
    assert o.flat[0] != obs.flat[0]
    rb = bytearray(p.response_bytes)
    priors = np.random.default_rng(2).random((5, 81)).astype(np.float32)
    values = np.random.default_rng(3).random(5).astype(np.float32)
    msg = p.pack_response(rb, 3, 17, version=9, priors=priors, values=values)
    assert len(msg) == p.response_size(5)
    a, rid, n, v, pr, va = p.unpack_response(rb)
    assert (a, rid, n, v) == (3, 17, 5, 9) and np.array_equal(pr, priors) and np.array_equal(va, values)
    with pytest.raises(ValueError):                                # more states than the slot holds
        p.pack_request(buf, 0, 0, 0, np.zeros((25, 5, 9, 9), np.uint8), np.ones((25, 81), bool))
    with pytest.raises(ValueError):                                # the wrong game
        p.pack_request(buf, 0, 0, 0, np.zeros((2, 2, 3, 3), np.uint8), np.ones((2, 9), bool))
    assert Payload.for_game(make_game("ultimate"), 24) == p


def _bound(server):
    server.take(max_wait=0)   # bind before the actor connects


def test_slots_serve_once_splits_a_mixed_batch_like_the_queue():
    t = SlotTransport(1, Payload((2,), 3, 3, "float32"))
    server = t.server_endpoint(0); _bound(server)
    a0, a1 = t.actor_endpoint(0, capacity=2), t.actor_endpoint(1, capacity=2)
    a0._open(); a1._open()
    for _ in range(2):
        server.take(max_wait=0.05)                                 # accept both connections (one per take)
    a0.post(np.full((3, 2), 1.0, np.float32), np.array([[1, 0, 1]] * 3, bool))
    a1.post(np.full((2, 2), 2.0, np.float32), np.array([[0, 1, 1]] * 2, bool))
    assert serve_once(server, lambda o, m: (_uniform_batch(o, m)[0], o[:, 0]), version=3, max_wait=0.5) == 5
    (r0,), (r1,) = a0.wait(1.0), a1.wait(1.0)
    assert r0.priors.shape == (3, 3) and np.allclose(r0.priors, [[0.5, 0, 0.5]] * 3) and np.all(r0.values == 1)
    assert r1.priors.shape == (2, 3) and np.allclose(r1.priors, [[0, 0.5, 0.5]] * 2) and np.all(r1.values == 2)
    assert r0.version == 3 and a0.in_flight == 0 and a1.in_flight == 0
    assert r0.priors.flags.owndata                                 # the actor's copy outlives the scratch buffer
    a0.close(); a1.close(); server.close(); t.close()


def test_slots_request_views_live_until_the_next_take():
    """The contract behind the zero-copy receive: a Request's arrays describe the staging row
    they were received into, which the next ``take`` reuses."""
    t = SlotTransport(1, Payload((2,), 2, 1))
    server = t.server_endpoint(0); _bound(server)
    ep = t.actor_endpoint(0, capacity=4)
    ep.post(np.array([[1, 1]], np.uint8), np.ones((1, 2), bool))
    server.take(max_wait=0.05)                                     # accept
    (first,) = server.take(max_wait=0.5)
    kept = first.obs.copy()
    assert np.array_equal(first.obs, [[1, 1]])
    ep.post(np.array([[2, 2]], np.uint8), np.ones((1, 2), bool))
    (second,) = server.take(max_wait=0.5)
    assert np.array_equal(second.obs, [[2, 2]]) and np.array_equal(first.obs, [[2, 2]])   # same row, overwritten
    assert np.array_equal(kept, [[1, 1]])                                                 # the copy is yours
    ep.close(); server.close(); t.close()


def test_slots_server_refuses_an_actor_with_another_layout():
    t = SlotTransport(1, Payload((2,), 2, 1))
    server = t.server_endpoint(0); _bound(server)
    other = SlotTransport(1, Payload((3,), 2, 1), addresses=t.addresses)   # same address, a different game
    ep = other.actor_endpoint(0, capacity=1)
    ep.post(np.zeros((1, 3), np.uint8), np.ones((1, 2), bool))
    with pytest.raises(ValueError, match="expects"):
        server.take(max_wait=0.5)
    ep.close(); server.close(); t.close()


def test_slots_round_is_bounded_by_the_staging_rows():
    t = SlotTransport(1, Payload((2,), 2, 1), rows=2)
    server = t.server_endpoint(0); _bound(server)
    ep = t.actor_endpoint(0, capacity=3)
    for k in range(3):
        ep.post(np.array([[k, k]], np.uint8), np.ones((1, 2), bool))
    server.take(max_wait=0.05)                                     # accept
    assert [r.request_id for r in server.take(max_wait=0.5)] == [0, 1]      # two rows: the third waits
    assert [r.request_id for r in server.take(max_wait=0.5)] == [2]
    ep.close(); server.close(); t.close()
