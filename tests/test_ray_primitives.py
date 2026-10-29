"""Ray plan step 3: the Ray flavour of the queue, the events and the store's board
(``async_az/ray_primitives.py``). Skipped without the ``ray`` extra; one Ray session per run."""
import os
import queue
import time

import pytest
import torch

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
ray = pytest.importorskip("ray")

from agents.network import make_net                                  # noqa: E402
from async_az.params import Board, ParameterStore                    # noqa: E402
from async_az.ray_primitives import RayBoard, RayFlags, RayQueue     # noqa: E402
from games import make_game                                          # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def ray_session():
    ray.init(num_cpus=4, include_dashboard=False, logging_level="ERROR")
    yield
    ray.shutdown()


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
