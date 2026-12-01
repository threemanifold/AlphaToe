"""
The Ray flavour of the primitives the roles are handed (Ray plan step 3). The roles call
``put`` / ``get`` on queues, ``is_set`` / ``set`` on events, the five ``Board`` operations on the
store's board, and the channel operations of ``channel.py``; these classes answer to the same
names, backed by Ray objects, so the roles run verbatim (``ray_plan.md``). Nothing here is
imported by the multiprocessing path; the Ray runtime (step 4) builds these after ``ray.init``.

    RayQueue    ``ray.util.queue.Queue`` (an actor holding a queue) raising the standard
                library's ``queue.Empty`` / ``queue.Full``, as the endpoints and roles expect
    RayFlags    one actor holding named booleans; ``RayFlags.event(name)`` is an event whose
                ``is_set`` is cached and refreshed at most every ``poll`` seconds (a flag never
                clears, so a cached True is final; a stop lands up to ``poll`` late)
    RayBoard    ``params.Board`` on an actor; ``version()`` cached the same way (the version
                only grows: a stale read is a slightly later reload), slot calls direct
    RayChannel  ``channel.Channel`` as two Ray queues, one per direction (``ray_channel_pair``);
                ``wait_any`` polls the learners' queues (no select over Ray queues); a send to a
                peer that left lands in a queue nobody reads, which the contract allows
    RayQueueTransport   the ``queue`` transport over ``RayQueue``: the existing endpoints verbatim

Measured on the laptop (``analysis/async_az/ray_bench.py``): an actor call is about 170 us,
so the caches keep the roles' per-batch checks off the wire.
"""
from __future__ import annotations

import os

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")   # Ray's uv-run worker hook hangs here

import queue
import time
from typing import Any, Sequence

import ray
from ray.util import queue as rq

from .channel import CLOSED, Closed
from .params import MAX_SERVERS
from .transport import _QueueTransport

POLL = 0.1          # seconds between refreshes of a cached flag / version read


class RayQueue:
    """A queue every actor can reach; ``maxsize`` 0 is unbounded."""

    def __init__(self, maxsize: int = 0):
        self.q = rq.Queue(maxsize=maxsize)

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
        try:
            self.q.put(item, block=block, timeout=timeout)
        except rq.Full:
            raise queue.Full from None

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        try:
            return self.q.get(block=block, timeout=timeout)
        except rq.Empty:
            raise queue.Empty from None

    def empty(self) -> bool:
        return self.q.empty()

    def qsize(self) -> int:
        return self.q.qsize()

    def shutdown(self) -> None:
        self.q.shutdown()


@ray.remote
class _FlagsActor:
    def __init__(self):
        self.flags: dict[str, bool] = {}

    def set(self, name: str) -> None:
        self.flags[name] = True

    def is_set(self, name: str) -> bool:
        return self.flags.get(name, False)


class RayEvent:
    """One named flag on a ``RayFlags`` actor, with the cached read described above."""

    def __init__(self, actor, name: str, poll: float = POLL):
        self.actor, self.name, self.poll = actor, name, poll
        self._set, self._t = False, float("-inf")

    def set(self) -> None:
        ray.get(self.actor.set.remote(self.name))
        self._set = True

    def is_set(self) -> bool:
        if not self._set and time.monotonic() - self._t >= self.poll:
            self._set = ray.get(self.actor.is_set.remote(self.name))
            self._t = time.monotonic()
        return self._set

    def refresh(self) -> bool:
        """An uncached read (tests, and anything that must see a flag now)."""
        self._set = self._set or ray.get(self.actor.is_set.remote(self.name))
        return self._set


class RayFlags:
    """The run's flags on one actor: ``event(name)`` hands out the events the roles hold."""

    def __init__(self, poll: float = POLL):
        self.actor = _FlagsActor.remote()
        self.poll = poll

    def event(self, name: str) -> RayEvent:
        return RayEvent(self.actor, name, self.poll)


@ray.remote
class _BoardActor:
    def __init__(self):
        self.v = -1
        self.loaded: list[int] = []

    def version(self) -> int:
        return self.v

    def set_version(self, version: int) -> None:
        self.v = version

    def register_server(self) -> int:
        if len(self.loaded) >= MAX_SERVERS:
            raise RuntimeError(f"more than {MAX_SERVERS} servers")
        self.loaded.append(-1)
        return len(self.loaded) - 1

    def report_loaded(self, slot: int, version: int) -> None:
        self.loaded[slot] = version

    def servers_loaded(self) -> list[int]:
        return list(self.loaded)


class RayBoard:
    """``params.Board`` on an actor (pass ``board=`` to ``ParameterStore``). Copies of this object
    in other processes share the actor; each keeps its own version cache."""

    def __init__(self, actor=None, poll: float = POLL):
        self.actor = actor if actor is not None else _BoardActor.remote()
        self.poll = poll
        self._v, self._t = -1, float("-inf")

    def version(self) -> int:
        if time.monotonic() - self._t >= self.poll:
            self._v = ray.get(self.actor.version.remote())
            self._t = time.monotonic()
        return self._v

    def set_version(self, version: int) -> None:
        ray.get(self.actor.set_version.remote(version))
        self._v, self._t = version, time.monotonic()

    def register_server(self) -> int:
        return ray.get(self.actor.register_server.remote())

    def report_loaded(self, slot: int, version: int) -> None:
        ray.get(self.actor.report_loaded.remote(slot, version))

    def servers_loaded(self) -> list[int]:
        return ray.get(self.actor.servers_loaded.remote())

    def __getstate__(self):
        return {"actor": self.actor, "poll": self.poll}        # a copy starts with an empty cache

    def __setstate__(self, state):
        self.__init__(state["actor"], state["poll"])


class RayChannel:
    """One end of a channel: sends on ``out``, receives on ``inp`` (the other end holds them
    swapped). ``poll`` and ``wait_any`` take a message off the queue and keep it for ``recv``."""

    def __init__(self, out: RayQueue, inp: RayQueue):
        self.out, self.inp = out, inp
        self._held: list = []

    def send(self, obj: Any) -> None:
        self.out.put(obj)

    def recv(self) -> Any:
        obj = self._held.pop(0) if self._held else self.inp.get()
        if isinstance(obj, str) and obj == CLOSED:
            raise Closed
        return obj

    def poll(self, timeout: float | None = None) -> bool:
        if self._held:
            return True
        try:
            self._held.append(self.inp.get(block=timeout != 0, timeout=timeout))
        except queue.Empty:
            return False
        return True

    def close(self) -> None:
        self.out.put(CLOSED)

    def release(self) -> None:
        pass                                        # no handle to drop: departure is the marker only

    def __getstate__(self):
        return {"out": self.out, "inp": self.inp}   # a copy elsewhere starts with nothing held

    def __setstate__(self, state):
        self.__init__(state["out"], state["inp"])

    @staticmethod
    def wait_any(channels: Sequence["RayChannel"], timeout: float, tick: float = 0.001) -> list["RayChannel"]:
        deadline = time.monotonic() + timeout
        while True:
            ready = [c for c in channels if c.poll(0)]
            if ready or time.monotonic() >= deadline:
                return ready
            time.sleep(tick)


def ray_channel_pair() -> tuple[RayChannel, RayChannel]:
    a, b = RayQueue(), RayQueue()
    return RayChannel(a, b), RayChannel(b, a)


class RayQueueTransport(_QueueTransport):
    """One shared request queue and one inbox per actor, all ``RayQueue``s; the endpoints are
    ``QueueActorEndpoint`` / ``QueueServerEndpoint`` unchanged. Build after ``ray.init``."""

    def _make_queue(self) -> RayQueue:
        return RayQueue()

    def close(self) -> None:
        for q in [self._requests, *self._inboxes.values()]:
            q.shutdown()
