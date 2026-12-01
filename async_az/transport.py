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

:class:`SocketTransport` (transport step 2) is the same interface over one connection per
(actor, server) pair: the server listens at an address (a Unix socket path, or ``host:port``
across machines), actors connect. Single writer and single reader on every connection, so no
shared lock; the server multiplexes its actors with ``connection.wait``; the actor posts each
request to the server with the fewest of its own requests in flight. Endpoints are plain data
(addresses) until first use, so they can be handed to a spawned process or built by a launcher
that never shared a parent with the server. Messages are still pickled ``Request`` /
``Response`` objects here.

:class:`SlotTransport` (transport step 3) keeps step 2's connections and replaces the pickled
objects with the slot layout of :mod:`async_az.payload` as the wire format: the actor packs a
request into one of its ``capacity`` slots and sends the used prefix with ``send_bytes``; the
server receives each message with ``recv_bytes_into`` into a row of a preallocated staging
region and hands out views into it (valid until its next ``take``); responses go back the same
way. Nothing is pickled or allocated on the hot path. Both ends are built from the same
:class:`~async_az.payload.Payload`, whose signature is checked in the handshake. Selected with
``transport="slots"``; ``"socket"`` stays as the pickled reference.

The endpoint interface (:class:`ActorEndpoint`, :class:`ServerEndpoint`) is a ``Protocol``: the
rest of the system only ever calls ``post`` / ``drain`` / ``wait`` and ``take`` / ``reply``, so
any carrier that provides them plugs in (that is how a shared-memory carrier will, too).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import socket
import tempfile
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as _wait
from pathlib import Path
from typing import Protocol

import numpy as np

from .payload import Payload


@dataclass
class Request:
    actor_id: int
    request_id: int
    obs: np.ndarray    # (n, *obs_shape); on the slots carrier a view into the server's staging region,
    mask: np.ndarray   # (n, action_size) bool; valid until the server's next ``take`` (copy to keep)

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


class ActorEndpoint(Protocol):
    """One actor's handle on the transport (what the actor calls; every carrier provides it)."""
    actor_id: int
    capacity: int
    in_flight: int

    def post(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Send one batch; returns its ``request_id``. Never blocks (:class:`InboxFull` at ``capacity``)."""
        ...

    def drain(self) -> list[Response]:
        """All responses that have arrived; never blocks."""
        ...

    def wait(self, timeout: float | None = None) -> list[Response]:
        """Block until at least one response has arrived (or ``timeout``), then drain."""
        ...


class ServerEndpoint(Protocol):
    """The inference server's handle (what ``serve_once`` calls; every carrier provides it)."""
    waited: float   # seconds the last ``take`` spent blocked before its first request (0 if one was waiting)

    def take(self, max_items: int = 1 << 30, max_wait: float = 0.0) -> list[Request]:
        """Up to ``max_items`` waiting requests. Waits at most ``max_wait`` s for the first one,
        then grabs the rest without waiting. Empty list if nothing came."""
        ...

    def reply(self, responses: list[Response]) -> None:
        """Route each response to its owner."""
        ...


class QueueActorEndpoint:
    """One actor's handle on a queue transport. Picklable for ``multiprocessing`` (holds queues)."""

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


class QueueServerEndpoint:
    """The inference server's handle on a queue transport: one shared request queue, one inbox per actor."""

    def __init__(self, requests: _Q, inboxes: dict[int, _Q]):
        self._requests = requests
        self._inboxes = inboxes
        self.waited = 0.0

    def take(self, max_items: int = 1 << 30, max_wait: float = 0.0) -> list[Request]:
        """Up to ``max_items`` waiting requests. Waits at most ``max_wait`` s for the first one,
        then grabs the rest without waiting. Empty list if nothing came."""
        out: list[Request] = []
        t0 = time.perf_counter()
        try:
            out.append(self._requests.get(block=max_wait > 0, timeout=max_wait or None))
        except queue.Empty:
            self.waited = time.perf_counter() - t0
            return out
        self.waited = time.perf_counter() - t0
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

    def actor_endpoint(self, actor_id: int, capacity: int = 64) -> QueueActorEndpoint:
        """Create (in the parent) the endpoint for ``actor_id``; hand it to that actor."""
        if actor_id in self._inboxes:
            raise ValueError(f"actor {actor_id} already registered")
        inbox = self._make_queue()
        self._inboxes[actor_id] = inbox
        return QueueActorEndpoint(actor_id, capacity, self._requests, inbox)

    def server_endpoint(self, index: int = 0) -> QueueServerEndpoint:
        """Create after all actor endpoints: the server must know every inbox. Every server gets
        the same endpoint (``index`` is for transports where servers differ)."""
        return QueueServerEndpoint(self._requests, dict(self._inboxes))

    def close(self) -> None:
        pass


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


# ====================================================================== sockets
def _parse(address: str):
    """``host:port`` -> (AF_INET, (host, port)); anything else is a Unix socket path."""
    if ":" in address and not address.startswith("/"):
        host, port = address.rsplit(":", 1)
        return socket.AF_INET, (host, int(port))
    return socket.AF_UNIX, address


def _set_buffers(sock: socket.socket, n: int) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, n)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, n)


def _connect(address: str, buffer_bytes: int, timeout: float) -> Connection:
    """Connect, retrying until the server has bound (it starts independently)."""
    fam, addr = _parse(address)
    t0 = time.perf_counter()
    while True:
        sock = socket.socket(fam, socket.SOCK_STREAM)
        try:
            sock.connect(addr)
            break
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            sock.close()
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f"no server at {address} after {timeout:.0f}s")
            time.sleep(0.05)
    _set_buffers(sock, buffer_bytes)
    return Connection(sock.detach())


class SocketActorEndpoint:
    """One connection per server, opened on first use; ``post`` picks the server with the fewest
    of this actor's requests in flight (round-robin on ties)."""

    def __init__(self, actor_id: int, capacity: int, addresses: list[str], buffer_bytes: int = 1 << 20,
                 connect_timeout: float = 60.0):
        self.actor_id, self.capacity, self.addresses = actor_id, capacity, list(addresses)
        self.buffer_bytes, self.connect_timeout = buffer_bytes, connect_timeout
        self._next_id = 0
        self.in_flight = 0
        self._conns: list[Connection] | None = None
        self.load = [0] * len(addresses)      # this actor's requests in flight, per server
        self._owner: dict[int, int] = {}       # request_id -> server index
        self._rr = 0

    def _open(self) -> list[Connection]:
        if self._conns is None:
            self._conns = [_connect(a, self.buffer_bytes, self.connect_timeout) for a in self.addresses]
            for c in self._conns:
                c.send(("actor", self.actor_id, self._signature()))   # handshake: the server maps the connection to us
        return self._conns

    # the wire format, overridden by the slots carrier
    def _signature(self):
        return None

    def _send_request(self, conn: Connection, rid: int, obs: np.ndarray, mask: np.ndarray) -> None:
        conn.send(Request(self.actor_id, rid, obs, mask))

    def _recv_response(self, conn: Connection) -> Response:
        return conn.recv()

    def post(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if self.in_flight >= self.capacity:
            raise InboxFull(f"actor {self.actor_id}: {self.in_flight} requests in flight (capacity {self.capacity})")
        if obs.shape[0] != mask.shape[0]:
            raise ValueError(f"obs batch {obs.shape[0]} != mask batch {mask.shape[0]}")
        conns = self._open()
        n = len(conns)
        j = min(range(n), key=lambda k: (self.load[k], (k - self._rr) % n))
        self._rr = (j + 1) % n
        rid = self._next_id
        self._next_id += 1
        self._send_request(conns[j], rid, obs, mask)
        self._owner[rid] = j
        self.load[j] += 1
        self.in_flight += 1
        return rid

    def _absorb(self, r: Response) -> None:
        self.load[self._owner.pop(r.request_id)] -= 1
        self.in_flight -= 1

    def drain(self) -> list[Response]:
        out: list[Response] = []
        for c in self._open():
            while c.poll():
                r = self._recv_response(c)
                self._absorb(r)
                out.append(r)
        return out

    def wait(self, timeout: float | None = None) -> list[Response]:
        if not _wait(self._open(), timeout):
            return []
        return self.drain()

    def close(self) -> None:
        for c in self._conns or []:
            c.close()
        self._conns = None


class SocketServerEndpoint:
    """Listens at ``address`` on first use; accepts actors as they come (inside ``take``), one
    connection each, and multiplexes them with ``wait``."""

    def __init__(self, address: str, buffer_bytes: int = 1 << 20):
        self.address, self.buffer_bytes = address, buffer_bytes
        self._lsock: socket.socket | None = None
        self._conns: dict[int, Connection] = {}      # actor_id -> connection
        self._actor_of: dict[Connection, int] = {}
        self.waited = 0.0

    def _bind(self) -> socket.socket:
        if self._lsock is None:
            fam, addr = _parse(self.address)
            if fam == socket.AF_UNIX and os.path.exists(addr):
                os.unlink(addr)
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.bind(addr)
            s.listen(1024)
            self._lsock = s
        return self._lsock

    def _accept(self) -> None:
        sock, _ = self._lsock.accept()
        _set_buffers(sock, self.buffer_bytes)
        conn = Connection(sock.detach())
        tag, actor_id, signature = conn.recv()
        if tag != "actor":
            raise ValueError(f"bad handshake {tag!r}")
        self._check_signature(actor_id, signature)
        self._conns[actor_id] = conn
        self._actor_of[conn] = actor_id

    # the wire format, overridden by the slots carrier
    def _check_signature(self, actor_id: int, signature) -> None:
        if signature is not None:
            raise ValueError(f"actor {actor_id} speaks the slot layout {signature}; this server expects pickled messages")

    def _begin_round(self) -> int:
        """Called at the start of ``take``; returns how many requests this round may hold."""
        return 1 << 30

    def _recv_request(self, conn: Connection) -> Request:
        return conn.recv()

    def _send_response(self, conn: Connection, r: Response) -> None:
        conn.send(r)

    def _drop(self, conn: Connection) -> None:
        actor_id = self._actor_of.pop(conn)
        del self._conns[actor_id]
        conn.close()

    @property
    def actors(self) -> list[int]:
        return sorted(self._conns)

    def take(self, max_items: int = 1 << 30, max_wait: float = 0.0) -> list[Request]:
        lsock = self._bind()
        max_items = min(max_items, self._begin_round())
        t0 = time.perf_counter()
        ready = _wait([lsock, *self._conns.values()], timeout=max_wait)
        self.waited = time.perf_counter() - t0
        out: list[Request] = []
        for obj in ready:
            if obj is lsock:
                self._accept()
                continue
            while len(out) < max_items and obj.poll():
                try:
                    out.append(self._recv_request(obj))
                except (EOFError, ConnectionError):   # the actor is gone (Linux resets the socket if it left
                    self._drop(obj)                   # with unread responses; macOS gives EOF)
                    break
        return out

    def reply(self, responses: list[Response]) -> None:
        for r in responses:
            self._send_response(self._conns[r.actor_id], r)

    def close(self) -> None:
        for c in list(self._conns.values()):
            c.close()
        self._conns.clear()
        self._actor_of.clear()
        if self._lsock is not None:
            self._lsock.close()
            self._lsock = None


class SocketTransport:
    """Addresses for ``n_servers`` servers (Unix socket paths under a short temp dir, or the
    ``addresses`` given, e.g. ``host:port`` across machines). Endpoints hold only addresses
    until first use."""

    def __init__(self, n_servers: int, addresses: list[str] | None = None, buffer_bytes: int = 1 << 20):
        self.buffer_bytes = buffer_bytes
        self.root: Path | None = None
        if addresses is None:
            self.root = Path(tempfile.mkdtemp(prefix="az_", dir="/tmp"))   # Unix socket paths are length-limited
            addresses = [str(self.root / f"s{j}.sock") for j in range(n_servers)]
        if len(addresses) != n_servers:
            raise ValueError(f"{len(addresses)} addresses for {n_servers} servers")
        self.addresses = list(addresses)

    def actor_endpoint(self, actor_id: int, capacity: int = 64) -> SocketActorEndpoint:
        return SocketActorEndpoint(actor_id, capacity, self.addresses, self.buffer_bytes)

    def server_endpoint(self, index: int = 0) -> SocketServerEndpoint:
        return SocketServerEndpoint(self.addresses[index], self.buffer_bytes)

    def close(self) -> None:
        for a in self.addresses:
            fam, addr = _parse(a)
            if fam == socket.AF_UNIX and os.path.exists(addr):
                os.unlink(addr)
        if self.root is not None and self.root.exists():
            try:
                self.root.rmdir()
            except OSError:
                pass


# ====================================================================== slots (raw bytes)
class SlotActorEndpoint(SocketActorEndpoint):
    """Step 2's connections, step 3's wire format: ``capacity`` request slots (one per request in
    flight; ``send_bytes`` has copied the used prefix out before it returns, so on sockets one
    would do, but the shared-memory carrier needs one per in-flight request and the slot index
    already travels in the header) and one response scratch buffer. Responses are copied out of
    the scratch, since the actor's games keep their priors across rounds."""

    def __init__(self, actor_id: int, capacity: int, addresses: list[str], payload: Payload,
                 buffer_bytes: int = 1 << 20, connect_timeout: float = 60.0):
        super().__init__(actor_id, capacity, addresses, buffer_bytes, connect_timeout)
        self.payload = payload
        self._slots: list[bytearray] | None = None
        self._free: list[int] = []
        self._slot_of: dict[int, int] = {}      # request_id -> slot
        self._scratch: bytearray | None = None

    def _signature(self):
        return self.payload.signature

    def _send_request(self, conn: Connection, rid: int, obs: np.ndarray, mask: np.ndarray) -> None:
        if self._slots is None:
            self._slots = [bytearray(self.payload.request_bytes) for _ in range(self.capacity)]
            self._free = list(range(self.capacity))
            self._scratch = bytearray(self.payload.response_bytes)
        k = self._free.pop()
        self._slot_of[rid] = k
        conn.send_bytes(self.payload.pack_request(self._slots[k], self.actor_id, rid, k, obs, mask))

    def _recv_response(self, conn: Connection) -> Response:
        conn.recv_bytes_into(self._scratch)
        actor_id, rid, n, version, priors, values = self.payload.unpack_response(self._scratch)
        self._free.append(self._slot_of.pop(rid))
        return Response(actor_id, rid, priors.copy(), values.copy(), version)


class SlotServerEndpoint(SocketServerEndpoint):
    """Receives each request into the next row of a staging region of ``rows`` request slots and
    returns views into it (valid until the next ``take``; a round holds at most ``rows``
    requests, the rest wait in their sockets); packs responses into one scratch buffer."""

    def __init__(self, address: str, payload: Payload, buffer_bytes: int = 1 << 20, rows: int = 256):
        super().__init__(address, buffer_bytes)
        self.payload, self.rows = payload, rows
        self._staging = bytearray(rows * payload.request_bytes)
        self._scratch = bytearray(payload.response_bytes)
        self._row = 0

    def _check_signature(self, actor_id: int, signature) -> None:
        if signature != self.payload.signature:
            raise ValueError(f"actor {actor_id} sends payload {signature}, this server expects {self.payload.signature}")

    def _begin_round(self) -> int:
        self._row = 0
        return self.rows

    def _recv_request(self, conn: Connection) -> Request:
        size = self.payload.request_bytes
        off = self._row * size
        self._row += 1
        conn.recv_bytes_into(self._staging, off)
        actor_id, rid, n, _slot, obs, mask = self.payload.unpack_request(memoryview(self._staging)[off:off + size])
        return Request(actor_id, rid, obs, mask)

    def _send_response(self, conn: Connection, r: Response) -> None:
        conn.send_bytes(self.payload.pack_response(self._scratch, r.actor_id, r.request_id, r.version, r.priors, r.values))


class SlotTransport(SocketTransport):
    """``SocketTransport`` with the slot layout as the wire format (``payload`` from the game)."""

    def __init__(self, n_servers: int, payload: Payload, addresses: list[str] | None = None,
                 buffer_bytes: int = 1 << 20, rows: int = 256):
        super().__init__(n_servers, addresses, buffer_bytes)
        self.payload, self.rows = payload, rows

    def actor_endpoint(self, actor_id: int, capacity: int = 64) -> SlotActorEndpoint:
        return SlotActorEndpoint(actor_id, capacity, self.addresses, self.payload, self.buffer_bytes)

    def server_endpoint(self, index: int = 0) -> SlotServerEndpoint:
        return SlotServerEndpoint(self.addresses[index], self.payload, self.buffer_bytes, self.rows)


TRANSPORTS = ("queue", "socket", "slots")


def make_transport(kind: str, ctx=None, n_servers: int = 1, payload: Payload | None = None,
                   addresses: list[str] | None = None):
    """``"queue"``: one shared request queue (``MPTransport``); ``"socket"``: per-pair connections,
    pickled messages; ``"slots"``: per-pair connections, the slot layout (needs ``payload``). The
    per-pair transports listen at Unix socket paths unless ``addresses`` (``host:port`` per
    server, e.g. on the servers' nodes under Ray) are given."""
    if kind == "queue":
        return MPTransport(ctx)
    if kind == "socket":
        return SocketTransport(n_servers, addresses)
    if kind == "slots":
        if payload is None:
            raise ValueError("the slots transport needs a Payload (from the game's shapes)")
        return SlotTransport(n_servers, payload, addresses)
    raise ValueError(f"unknown transport {kind!r} ({' | '.join(TRANSPORTS)})")


def gather(reqs: list[Request]) -> tuple[np.ndarray, np.ndarray]:
    """The batch of a round: the requests' states concatenated (fresh arrays)."""
    return np.concatenate([r.obs for r in reqs]), np.concatenate([r.mask for r in reqs])


def serve_once(server: ServerEndpoint, evaluate_batch, version: int,
               max_items: int = 1 << 30, max_wait: float = 0.0, gather=gather) -> int:
    """One server round: take waiting requests, evaluate them as a single batch, reply.

    ``gather(requests) -> (obs (B, *shape), mask (B, A))`` builds the batch (the default
    concatenates into fresh arrays; the GPU server gathers into pinned buffers);
    ``evaluate_batch(obs, mask) -> (priors (B, A), values (B,))``. Returns the number of
    states served (0 if nothing was waiting). This is the kernel the inference server loops over."""
    reqs = server.take(max_items, max_wait)
    if not reqs:
        return 0
    obs, mask = gather(reqs)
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
