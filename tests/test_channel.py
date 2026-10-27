"""The learner <-> replay channel protocol (``async_az/channel.py``) on its pipe implementation."""
import multiprocessing as mp
import time

import numpy as np
import pytest

from async_az.channel import Closed, PipeChannel, channel_pair, wait_any


def test_send_recv_poll_round_trip():
    a, b = channel_pair()
    assert not b.poll(0.01)
    a.send(("sample", 8))
    assert b.poll(0.5) and b.recv() == ("sample", 8)
    b.send((np.zeros(3), np.ones(2)))                     # arrays, as the service answers
    x, y = a.recv()
    assert x.shape == (3,) and y.sum() == 2.0


def test_wait_any_returns_the_ready_channels_and_waits_out_an_empty_list():
    (a1, b1), (a2, b2) = channel_pair(), channel_pair()
    assert wait_any([b1, b2], 0.01) == []
    a2.send("x")
    assert wait_any([b1, b2], 0.5) == [b2]
    t = time.perf_counter()
    assert wait_any([], 0.05) == []
    assert time.perf_counter() - t >= 0.04


def test_close_is_seen_as_closed_by_the_other_side():
    a, b = channel_pair()
    a.send("last")
    a.close()
    assert b.recv() == "last"                             # what was sent before the close still arrives
    with pytest.raises(Closed):
        b.recv()
    b.close()                                             # closing towards a gone peer is harmless


def _exit_without_closing(ch):
    ch.send("hello")                                      # then the process ends, leaving the end open


def test_a_dead_peer_is_closed_too_once_the_parent_released_its_copy():
    ctx = mp.get_context("spawn")
    a, b = channel_pair(ctx)
    p = ctx.Process(target=_exit_without_closing, args=(a,))
    p.start()
    a.release()                                           # the child holds the only copy now
    assert b.recv() == "hello"
    p.join(10)
    with pytest.raises(Closed):
        b.recv()
    assert isinstance(a, PipeChannel)


def test_send_to_a_peer_that_left_is_closed_not_an_error():
    a, b = channel_pair()
    a.send(("sample", 8))
    a.close()                                             # the request is still ahead of the marker
    assert b.recv() == ("sample", 8)
    with pytest.raises(Closed):
        b.send("the answer")                              # a broken pipe is a departure, not an error
    with pytest.raises(Closed):
        b.recv()
