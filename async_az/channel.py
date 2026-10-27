"""
The learner <-> replay channel (Ray plan step 2, seam A): one duplex link per learner, over
which the learner sends commands (``("sample", n)``, ``("published", v)``, ...) and the replay
service sends the answers back in order. One writer and one reader per direction, no shared
lock. Four operations and a select:

    send(obj)                 post one message
    recv()                    the next message (blocks); raises ``Closed`` once the other side left
    poll(timeout) -> bool     is there a message to read within ``timeout`` seconds
    close()                   tell the other side we are leaving, then drop the link
    wait_any(channels, t)     the channels with something to read, within ``t`` seconds

``PipeChannel`` wraps one end of a ``multiprocessing`` pipe (``channel_pair(ctx)`` makes both
ends); its select is ``multiprocessing.connection.wait``. A Ray implementation (two queues per
learner) follows in step 3; ``wait_any`` dispatches through the class of the channels, so the
replay loop never knows which it holds.

Departure is part of the protocol: ``close()`` sends a ``CLOSED`` marker before dropping the
link, and the reader's ``recv`` turns the marker into ``Closed``. For pipes an ``EOFError``
(the other process died, or exited without closing) becomes the same ``Closed``, so a crashed
learner is still noticed; that fallback needs every other holder of the learner's end to have
released its copy (``release()``: drop this process's handle without saying goodbye), which
the driver does after spawning the learner. A ``send`` to a peer that already left (messages
it posted before the marker are still answered) raises ``Closed`` as well, never an error: on
the pipe that is the broken-pipe case, on Ray queues it is silent.
"""
from __future__ import annotations

import time
from multiprocessing.connection import Connection, wait
from typing import Any, Protocol, Sequence, runtime_checkable

CLOSED = "__channel_closed__"


class Closed(Exception):
    """The other side of the channel closed it, or is gone."""


@runtime_checkable
class Channel(Protocol):
    def send(self, obj: Any) -> None: ...
    def recv(self) -> Any: ...
    def poll(self, timeout: float | None = None) -> bool: ...
    def close(self) -> None: ...
    def release(self) -> None: ...


def wait_any(channels: Sequence[Channel], timeout: float) -> list:
    """The channels with a message to read, waiting at most ``timeout`` seconds for the first.
    With no channels it just waits out the timeout (so a loop with nobody connected does not
    spin)."""
    if not channels:
        time.sleep(timeout)
        return []
    return type(channels[0]).wait_any(channels, timeout)


class PipeChannel:
    """One end of a duplex ``multiprocessing`` pipe."""

    def __init__(self, conn: Connection):
        self.conn = conn

    def send(self, obj: Any) -> None:
        try:
            self.conn.send(obj)
        except BrokenPipeError:       # every handle of the other end is closed: the peer left
            raise Closed from None

    def recv(self) -> Any:
        try:
            obj = self.conn.recv()
        except EOFError:
            raise Closed from None
        if isinstance(obj, str) and obj == CLOSED:
            raise Closed
        return obj

    def poll(self, timeout: float | None = None) -> bool:
        return self.conn.poll(timeout)

    def close(self) -> None:
        try:
            self.conn.send(CLOSED)
        except (OSError, ValueError):     # the other side is already gone, or this end was released
            pass
        self.conn.close()

    def release(self) -> None:
        self.conn.close()

    @staticmethod
    def wait_any(channels: Sequence[PipeChannel], timeout: float) -> list[PipeChannel]:
        ready = wait([c.conn for c in channels], timeout)
        return [c for c in channels if c.conn in ready]


def channel_pair(ctx=None) -> tuple[PipeChannel, PipeChannel]:
    """Both ends of a new pipe channel (``ctx``: a multiprocessing context; default the module)."""
    import multiprocessing as mp
    a, b = (ctx or mp).Pipe()
    return PipeChannel(a), PipeChannel(b)
