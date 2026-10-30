"""Ray plan step 3: the Ray flavour of the queue, the events and the store's board
(``async_az/ray_primitives.py``). Skipped without the ``ray`` extra; one Ray session per run."""
import os
import queue
import time

import pytest
import torch

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
ray = pytest.importorskip("ray")

import numpy as np                                                   # noqa: E402

from agents.network import make_net                                  # noqa: E402
from async_az.channel import Channel, Closed, wait_any               # noqa: E402
from async_az.params import Board, ParameterStore                    # noqa: E402
from async_az.transport import make_transport                       # noqa: E402
from async_az.ray_primitives import (RayBoard, RayChannel, RayFlags, RayQueue, RayQueueTransport,   # noqa: E402
                                     ray_channel_pair)
from async_az.replay_buffer import ReplayClient, run_replay_process  # noqa: E402
from async_az.transport import serve_once                            # noqa: E402
from games import make_game                                          # noqa: E402


pytestmark = pytest.mark.usefixtures("ray_session")       # one Ray session per run (conftest.py)


@ray.remote
def _put_all(q, items):
    for x in items:
        q.put(x)


@ray.remote
def _is_set(ev):
    return ev.is_set()


@ray.remote
def _report(board, slot, version):
    board.report_loaded(slot, version)
    return board.version()


def test_queue_is_shared_and_raises_the_standard_empty_and_full():
    q = RayQueue()
    with pytest.raises(queue.Empty):
        q.get(block=False)
    with pytest.raises(queue.Empty):
        q.get(timeout=0.05)
    ray.get(_put_all.remote(q, [1, 2]))                   # put from another process
    assert q.get(timeout=5) == 1 and q.get(block=False) == 2 and q.empty()
    small = RayQueue(maxsize=1)
    small.put("a")
    with pytest.raises(queue.Full):
        small.put("b", block=False)
    q.shutdown(); small.shutdown()


def test_event_is_cached_and_seen_across_processes():
    flags = RayFlags(poll=10.0)
    a, b = flags.event("stop"), flags.event("stop")
    assert not a.is_set() and not b.is_set()
    b.set()
    assert not a.is_set()                                   # cached: refreshed at most every 10 s
    assert a.refresh()                                      # the uncached read sees it
    assert ray.get(_is_set.remote(flags.event("stop")))     # a fresh copy in another process sees it
    assert not flags.event("finish").is_set()               # other names are independent
    fast = RayFlags(poll=0.0).event("x")
    assert not fast.is_set()
    fast.set()
    assert fast.is_set()


def test_board_behind_the_store_across_processes(tmp_path):
    g = make_game("tictactoe")
    torch.manual_seed(0); net = make_net(g, "mlp", 16, 1)
    board = RayBoard(poll=10.0)
    assert isinstance(board, Board)
    store = ParameterStore(tmp_path / "p", board=board)
    store.publish(net, 0)
    store.publish(net, 1)
    assert store.version == 1                               # set_version updates the publisher's cache
    with pytest.raises(ValueError):
        store.publish(net, 1)
    slot = store.register_server()
    assert store.servers_loaded() == [-1]
    assert ray.get(_report.remote(board, slot, 1)) == 1     # a copy elsewhere: own cache, same actor
    assert store.servers_loaded() == [1] and store.servers_at(1)
    other = RayBoard(board.actor, poll=0.0)
    assert other.version() == 1
    store.truncate(1)
    assert board.version() == 0 and other.version() == 0
    resumed = ParameterStore(tmp_path / "p", board=RayBoard(poll=0.0))   # the directory seeds a fresh board
    assert resumed.version == 0


def test_cached_version_refreshes_after_poll():
    board = RayBoard(poll=0.05)
    other = RayBoard(board.actor, poll=0.05)
    assert other.version() == -1
    board.set_version(3)
    t0 = time.monotonic()
    while other.version() != 3:
        assert time.monotonic() - t0 < 2.0
        time.sleep(0.01)
    assert time.monotonic() - t0 >= 0.03                    # it waited for the poll interval


# ---------------------------------------------------------------------------------- channel
def test_channel_round_trip_poll_and_wait_any():
    a, b = ray_channel_pair()
    assert isinstance(a, Channel) and not b.poll(0.05)
    a.send(("sample", 8))
    assert b.poll(5) and b.poll(0) and b.recv() == ("sample", 8)     # poll holds the message for recv
    b.send((np.zeros(3), np.ones(2)))
    x, y = a.recv()
    assert x.shape == (3,) and y.sum() == 2.0
    (a1, b1), (a2, b2) = ray_channel_pair(), ray_channel_pair()
    assert wait_any([b1, b2], 0.05) == []
    a2.send("x")
    assert wait_any([b1, b2], 5) == [b2] and b2.recv() == "x"
    t = time.monotonic()
    assert wait_any([], 0.05) == [] and time.monotonic() - t >= 0.04


def test_channel_close_is_closed_and_a_send_to_a_gone_peer_is_silent():
    a, b = ray_channel_pair()
    a.send("last")
    a.close()
    assert b.recv() == "last"
    with pytest.raises(Closed):
        b.recv()
    b.send("the answer")                                    # nobody reads it; no error (the contract)
    b.close()


@ray.remote
def _serve(ingest, ends):
    run_replay_process("tictactoe", 20, True, 0, ingest, ends, staged=False, poll=0.01)
    return "left"


def test_replay_service_as_a_ray_task_over_ray_channels():
    """The unchanged replay loop (``wait_any`` over channels, ``queue.Empty`` on the ingest
    queue, the close marker) runs in a Ray worker with Ray primitives only."""
    learner_end, service_end = ray_channel_pair()
    ingest = RayQueue()
    ref = _serve.remote(ingest, [service_end])
    client = ReplayClient(learner_end)
    assert client.info()["games"] == 0
    assert client.published(3)["games"] == 0
    client.stop()
    assert ray.get(ref, timeout=30) == "left"
    ingest.shutdown()


# -------------------------------------------------------------------------------- transport
@ray.remote
def _actor_task(endpoint, n_requests):
    ok = True
    for k in range(n_requests):
        obs = np.full((2, 3), endpoint.actor_id * 100 + k, dtype=np.float32)
        endpoint.post(obs, np.ones((2, 4), bool))
        resp = endpoint.wait(timeout=10.0)
        ok &= len(resp) == 1 and resp[0].request_id == k and bool(np.all(resp[0].values == endpoint.actor_id * 100 + k))
    return endpoint.actor_id, ok


def _free_address() -> str:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return "127.0.0.1:%d" % s.getsockname()[1]


@pytest.mark.parametrize("kind", ["queue", "socket"])
def test_transport_round_trip_with_actor_tasks(kind):
    """The Ray queue transport, and the existing socket transport at a host:port address with the
    actors in Ray tasks (how the Ray runtime wires socket/slots: Ray off the request path)."""
    t = RayQueueTransport() if kind == "queue" else make_transport("socket", None, 1, addresses=[_free_address()])
    n_actors, n_requests = 3, 5
    eps = [t.actor_endpoint(i, capacity=4) for i in range(n_actors)]
    server = t.server_endpoint()
    refs = [_actor_task.remote(ep, n_requests) for ep in eps]
    served, results = 0, {}
    t0 = time.monotonic()
    while refs and time.monotonic() - t0 < 60:
        served += serve_once(server, lambda o, m: (np.ones(m.shape, np.float32) / m.shape[1], o[:, 0]),
                             version=1, max_wait=0.05)
        done, refs = ray.wait(refs, timeout=0)
        for aid, ok in ray.get(done):
            results[aid] = ok
    assert served == n_actors * n_requests * 2
    assert results == {i: True for i in range(n_actors)}
    t.close()
