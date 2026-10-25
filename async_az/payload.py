"""
Slot layout: the wire format of transport step 3 (and the memory layout of step 4).

A :class:`Payload` describes, from the game's shapes, where every byte of a request and of a
response lives, so that both ends can be built from the same description and never have to
parse one. Both sides then agree out of band on what pickle would otherwise describe in band.

Request (one per group per search round)::

    header  16 B   actor_id, request_id, n, slot      (4 x int32, little-endian)
    obs     n x obs_row bytes   (n, *obs_shape) obs_dtype        n <= max_states
    mask    n x action_size     (n, action_size) bool

Response::

    header  16 B   actor_id, request_id, n, version
    priors  n x action_size x 4   (n, action_size) float32
    values  n x 4                 (n,) float32

``n`` is the number of states in the request (the group's games that have a leaf to evaluate
this round), ``slot`` the index of the actor's region the request was written in (used by the
shared-memory carrier; informational on sockets). A message is the used prefix of a slot:
``request_size(n)`` / ``response_size(n)`` bytes. The obs and mask blocks are contiguous after
the header, so the mask's offset depends on ``n`` and the views are made per message
(``np.frombuffer`` over a slice of the buffer: a description, not a copy, ~1 µs).

The views :meth:`unpack_request` returns describe the buffer they were read from; they are
valid until that buffer is reused (on the server: until the next ``take``). Anything that must
outlive that is copied by the caller.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from math import prod

import numpy as np

_HDR = struct.Struct("<iiii")
HEADER_BYTES = _HDR.size


@dataclass(frozen=True)
class Payload:
    obs_shape: tuple[int, ...]
    action_size: int
    max_states: int             # the most states one request may carry (the actor's G / K, rounded up)
    obs_dtype: str = "uint8"    # what the actor puts on the wire (0/1 planes travel as bytes)

    @classmethod
    def for_game(cls, game, max_states: int, obs_dtype: str = "uint8") -> "Payload":
        return cls(tuple(game.observation_shape), int(game.action_size), int(max_states), obs_dtype)

    def __post_init__(self):
        if self.max_states < 1 or self.action_size < 1 or not self.obs_shape:
            raise ValueError(f"bad payload spec {self}")
        np.dtype(self.obs_dtype)  # must be a dtype

    # ---- sizes ---------------------------------------------------------------
    @property
    def obs_row(self) -> int:
        return prod(self.obs_shape) * np.dtype(self.obs_dtype).itemsize

    @property
    def mask_row(self) -> int:
        return self.action_size

    @property
    def request_bytes(self) -> int:
        """One request slot (the largest message)."""
        return self.request_size(self.max_states)

    @property
    def response_bytes(self) -> int:
        return self.response_size(self.max_states)

    def request_size(self, n: int) -> int:
        return HEADER_BYTES + n * (self.obs_row + self.mask_row)

    def response_size(self, n: int) -> int:
        return HEADER_BYTES + n * (self.action_size + 1) * 4

    @property
    def signature(self) -> tuple:
        """What both ends must agree on (checked in the connection handshake)."""
        return (self.obs_shape, self.obs_dtype, self.action_size, self.max_states)

    # ---- requests ------------------------------------------------------------
    def pack_request(self, buf, actor_id: int, request_id: int, slot: int, obs: np.ndarray, mask: np.ndarray) -> memoryview:
        """Write ``obs``/``mask`` and the header into ``buf`` (a request slot); returns the used prefix."""
        n = int(obs.shape[0])
        if n > self.max_states:
            raise ValueError(f"request of {n} states exceeds max_states {self.max_states}")
        if tuple(obs.shape[1:]) != self.obs_shape or mask.shape != (n, self.action_size):
            raise ValueError(f"shapes {obs.shape} / {mask.shape} do not match payload {self.obs_shape} / {self.action_size}")
        _HDR.pack_into(buf, 0, actor_id, request_id, n, slot)
        o, m = self._request_views(buf, n)
        o[...] = obs
        m[...] = mask
        return memoryview(buf)[:self.request_size(n)]

    def unpack_request(self, buf) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
        """``(actor_id, request_id, n, slot, obs, mask)``; the arrays are views into ``buf``."""
        actor_id, request_id, n, slot = _HDR.unpack_from(buf, 0)
        o, m = self._request_views(buf, n)
        return actor_id, request_id, n, slot, o, m

    def _request_views(self, buf, n: int) -> tuple[np.ndarray, np.ndarray]:
        o = np.frombuffer(buf, self.obs_dtype, n * prod(self.obs_shape), HEADER_BYTES).reshape(n, *self.obs_shape)
        m = np.frombuffer(buf, np.bool_, n * self.action_size, HEADER_BYTES + n * self.obs_row).reshape(n, self.action_size)
        return o, m

    # ---- responses -----------------------------------------------------------
    def pack_response(self, buf, actor_id: int, request_id: int, version: int,
                      priors: np.ndarray, values: np.ndarray) -> memoryview:
        n = int(values.shape[0])
        if n > self.max_states or priors.shape != (n, self.action_size):
            raise ValueError(f"response shapes {priors.shape} / {values.shape} do not match payload")
        _HDR.pack_into(buf, 0, actor_id, request_id, n, version)
        p, v = self._response_views(buf, n)
        p[...] = priors
        v[...] = values
        return memoryview(buf)[:self.response_size(n)]

    def unpack_response(self, buf) -> tuple[int, int, int, int, np.ndarray, np.ndarray]:
        """``(actor_id, request_id, n, version, priors, values)``; the arrays are views into ``buf``."""
        actor_id, request_id, n, version = _HDR.unpack_from(buf, 0)
        p, v = self._response_views(buf, n)
        return actor_id, request_id, n, version, p, v

    def _response_views(self, buf, n: int) -> tuple[np.ndarray, np.ndarray]:
        p = np.frombuffer(buf, np.float32, n * self.action_size, HEADER_BYTES).reshape(n, self.action_size)
        v = np.frombuffer(buf, np.float32, n, HEADER_BYTES + n * self.action_size * 4)
        return p, v
