"""
Protocol and transport between actors and inference servers (step 2 of the async design).

Messages
--------
* :class:`Request`  — one batch of encoded observations + legal masks from one actor,
  tagged with ``actor_id`` (routing) and ``request_id`` (matching inside the actor).
* :class:`Response` — priors, values and the weight ``version`` that produced them, tagged
  the same way so the actor can resume the right games and stamp their positions.

Endpoints
---------
* :class:`ActorEndpoint`  — ``post(obs, mask)`` never blocks (raises :class:`InboxFull` when
  ``capacity`` requests are already in flight: that is the backpressure), ``drain()`` returns
  whatever answers have arrived, ``wait()`` blocks until at least one has.
* :class:`ServerEndpoint` — ``take(max_items, max_wait)`` returns the requests waiting (at
  most ``max_items``, waiting at most ``max_wait`` seconds for the first), ``reply()`` routes
  responses to their owners' inboxes. The server never waits on an actor.

Transports
----------
Same endpoints over different queues: :class:`LocalTransport` (one process, ``queue.Queue``)
and :class:`MPTransport` (``multiprocessing`` queues; endpoints are created in the parent and
handed to child processes; the parent must keep the transport and the endpoints referenced
while the children start, because spawned children open the underlying semaphores by name
only after importing, and ``Process.start()`` drops the parent's references to its arguments). Observations are encoded by the actor, so the server never sees
a game state and the shapes in a request are fixed per game.

Deliberately simple: everything travels through queues (pickled). A shared-memory transport
(actor-owned slot regions + small descriptors, see the architecture doc) is a later
optimisation behind this same interface, to be measured against this one.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Request:
    actor_id: int
    request_id: int
    obs: np.ndarray    # (n, *obs_shape)
    mask: np.ndarray   # (n, action_size) bool

    @property
    def n(self) -> int:
        return int(self.obs.shape[0])


@dataclass
class Response:
    actor_id: int
    request_id: int
    priors: np.ndarray   # (n, action_size) float32
    values: np.ndarray   # (n,) float32
    version: int         # weights that produced this answer (one forward pass => one version)

    @property
    def n(self) -> int:
        return int(self.values.shape[0])


class InboxFull(Exception):
    """The actor already has ``capacity`` requests in flight; drain the inbox first."""


class _Q(Protocol):  # the subset of queue.Queue / multiprocessing.Queue we use
    def put(self, item, block: bool = True, timeout: float | None = None) -> None: ...
    def get(self, block: bool = True, timeout: float | None = None): ...


class ActorEndpoint:
    """One actor's handle on the transport. Picklable for ``multiprocessing`` (holds queues)."""

    def __init__(self, actor_id: int, capacity: int, outbox: _Q, inbox: _Q):
        self.actor_id = actor_id
        self.capacity = capacity
        self._outbox = outbox
        self._inbox = inbox
        self._next_id = 0
        self.in_flight = 0

    def post(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Send one batch; returns its ``request_id``. Never blocks."""
        if self.in_flight >= self.capacity:
            raise InboxFull(f"actor {self.actor_id}: {self.in_flight} requests in flight (capacity {self.capacity})")
        if obs.shape[0] != mask.shape[0]:
            raise ValueError(f"obs batch {obs.shape[0]} != mask batch {mask.shape[0]}")
        rid = self._next_id
        self._next_id += 1
        self._outbox.put(Request(self.actor_id, rid, obs, mask))
        self.in_flight += 1
        return rid

    def drain(self) -> list[Response]:
        """All responses that have arrived; never blocks."""
        out: list[Response] = []
        while True:
            try:
                out.append(self._inbox.get(block=False))
            except queue.Empty:
                break
        self.in_flight -= len(out)
        return out

    def wait(self, timeout: float | None = None) -> list[Response]:
        """Block until at least one response has arrived (or ``timeout``), then drain."""
        try:
            first = self._inbox.get(block=True, timeout=timeout)
        except queue.Empty:
            return []
        self.in_flight -= 1
        return [first] + self.drain()


class ServerEndpoint:
    """The inference server's handle: take waiting requests, reply to their owners."""

    def __init__(self, requests: _Q, inboxes: dict[int, _Q]):
        self._requests = requests
        self._inboxes = inboxes

    def take(self, max_items: int = 1 << 30, max_wait: float = 0.0) -> list[Request]:
        """Up to ``max_items`` waiting requests. Waits at most ``max_wait`` s for the first one,
        then grabs the rest without waiting. Empty list if nothing came."""
        out: list[Request] = []
        try:
            out.append(self._requests.get(block=max_wait > 0, timeout=max_wait or None))
        except queue.Empty:
            return out
        while len(out) < max_items:
            try:
                out.append(self._requests.get(block=False))
            except queue.Empty:
                break
        return out

    def reply(self, responses: list[Response]) -> None:
        for r in responses:
            self._inboxes[r.actor_id].put(r)


class _QueueTransport:
    def __init__(self):
        self._requests = self._make_queue()
        self._inboxes: dict[int, _Q] = {}

    def _make_queue(self) -> _Q:
        raise NotImplementedError

    def actor_endpoint(self, actor_id: int, capacity: int = 64) -> ActorEndpoint:
        """Create (in the parent) the endpoint for ``actor_id``; hand it to that actor."""
        if actor_id in self._inboxes:
            raise ValueError(f"actor {actor_id} already registered")
        inbox = self._make_queue()
        self._inboxes[actor_id] = inbox
        return ActorEndpoint(actor_id, capacity, self._requests, inbox)

    def server_endpoint(self) -> ServerEndpoint:
        """Create after all actor endpoints: the server must know every inbox."""
        return ServerEndpoint(self._requests, dict(self._inboxes))


class LocalTransport(_QueueTransport):
    """Everything in one process (tests, debugging, single-process runs)."""

    def _make_queue(self):
        return queue.Queue()


class MPTransport(_QueueTransport):
    """Actors and server in separate processes on one machine."""

    def __init__(self, ctx: mp.context.BaseContext | None = None):
        self._ctx = ctx or mp.get_context("spawn")
        super().__init__()

    def _make_queue(self):
        return self._ctx.Queue()


def serve_once(server: ServerEndpoint, evaluate_batch, version: int,
               max_items: int = 1 << 30, max_wait: float = 0.0) -> int:
    """One server round: take waiting requests, evaluate them as a single batch, reply.

    ``evaluate_batch(obs (B, *shape), mask (B, A)) -> (priors (B, A), values (B,))``.
    Returns the number of states served (0 if nothing was waiting). This is the kernel the
    inference server process loops over."""
    reqs = server.take(max_items, max_wait)
    if not reqs:
        return 0
    obs = np.concatenate([r.obs for r in reqs])
    mask = np.concatenate([r.mask for r in reqs])
    priors, values = evaluate_batch(obs, mask)
    priors = np.asarray(priors, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    out, i = [], 0
    for r in reqs:
        out.append(Response(r.actor_id, r.request_id, priors[i:i + r.n], values[i:i + r.n], version))
        i += r.n
    server.reply(out)
    return i


def wait_until(predicate, timeout: float, poll: float = 0.005) -> bool:
    """Small helper for tests and shutdown logic."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if predicate():
            return True
        time.sleep(poll)
    return predicate()
