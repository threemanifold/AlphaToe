"""
Parameter store (step 4): the canonical, versioned weights.

A directory of ``v000012.pt`` files written atomically, a ``latest`` pointer, and a *board*
(``Board``) every process can read and write without touching the files:

* ``version``: the newest published version (servers compare it with theirs between rounds
  and reload when it moved: the *pull* path);
* a per-server slot holding the version that server has loaded, so a driver can wait until
  every server serves version v (the sync driver needs that before each generation phase).

The board is the one piece of the store that is not a file (Ray plan step 2, seam B): the
multiprocessing board (``MPBoard``) is shared memory from the context, a Ray board is an actor
every node can reach; the store only delegates. The version lives inside the weight file
(``net.meta["version"]``); whoever loads a file takes the number from there, never from a
local counter. Push delivery (notify on publish, GPU-to-GPU transfer for large models) is a
later addition; the directory stays the canonical copy for late joiners, evaluators and resume
either way. Not a process.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agents.network import PolicyValueNet

MAX_SERVERS = 64


@runtime_checkable
class Board(Protocol):
    """The store's shared state: the published version and what each server has loaded."""
    def version(self) -> int: ...
    def set_version(self, version: int) -> None: ...
    def register_server(self) -> int: ...
    def report_loaded(self, slot: int, version: int) -> None: ...
    def servers_loaded(self) -> list[int]: ...


class MPBoard:
    """Shared memory from a multiprocessing context: inherited by the children at spawn."""

    def __init__(self, ctx: mp.context.BaseContext | None = None):
        ctx = ctx or mp.get_context("spawn")
        self._version = ctx.Value("i", -1)                  # -1: nothing published yet
        self._loaded = ctx.Array("i", MAX_SERVERS)          # version each registered server has loaded
        self._n_servers = ctx.Value("i", 0)
        for i in range(MAX_SERVERS):
            self._loaded[i] = -1

    def version(self) -> int:
        return int(self._version.value)

    def set_version(self, version: int) -> None:
        self._version.value = version

    def register_server(self) -> int:
        with self._n_servers.get_lock():
            slot = self._n_servers.value
            if slot >= MAX_SERVERS:
                raise RuntimeError(f"more than {MAX_SERVERS} servers")
            self._n_servers.value = slot + 1
        return slot

    def report_loaded(self, slot: int, version: int) -> None:
        self._loaded[slot] = version

    def servers_loaded(self) -> list[int]:
        return [int(self._loaded[i]) for i in range(int(self._n_servers.value))]


class ParameterStore:
    def __init__(self, root: str | Path, ctx: mp.context.BaseContext | None = None,
                 board: Board | None = None):
        """``board``: where the version and the servers' loaded slots live; default a
        multiprocessing board from ``ctx`` (the Ray runtime passes its own)."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.board = board if board is not None else MPBoard(ctx)
        latest = self.root / "latest"
        if latest.exists():                                 # resume: pick up where the directory is
            self.board.set_version(int(latest.read_text()))

    # ------------------------------------------------------------------ versions
    @property
    def version(self) -> int:
        return self.board.version()

    def path(self, version: int) -> Path:
        return self.root / f"v{version:06d}.pt"

    def publish(self, net, version: int, **meta: Any) -> Path:
        """Write ``net`` as ``version`` (must increase) and announce it."""
        if version <= self.version:
            raise ValueError(f"version {version} is not newer than the published {self.version}")
        path = self.path(version)
        tmp = path.with_name(path.name + ".tmp")
        net.save(tmp, version=version, **meta)
        os.replace(tmp, path)
        tmp_latest = self.root / "latest.tmp"
        tmp_latest.write_text(str(version))
        os.replace(tmp_latest, self.root / "latest")
        self.board.set_version(version)
        return path

    def truncate(self, version: int) -> list[Path]:
        """Resume: forget ``version`` and everything newer (files removed, ``latest`` rewound to
        ``version - 1``), so that the resumed learner publishes its checkpoint as ``version``
        exactly as a fresh one publishes 0. Call before the servers start. Returns the removed
        files."""
        removed = []
        for f in sorted(self.root.glob("v*.pt")):
            if int(f.stem[1:]) >= version:
                f.unlink()
                removed.append(f)
        latest = self.root / "latest"
        if version - 1 >= 0:
            latest.write_text(str(version - 1))
        elif latest.exists():
            latest.unlink()
        self.board.set_version(version - 1)
        return removed

    def load(self, version: int | None = None) -> tuple[PolicyValueNet, int]:
        """``(net, version)`` for ``version`` (default: the newest published)."""
        if version is None:
            version = self.version
        if version < 0:
            raise FileNotFoundError(f"{self.root}: nothing published")
        net = PolicyValueNet.load(self.path(version))
        return net, version_of(net)

    # ------------------------------------------------------------------ servers
    def register_server(self) -> int:
        """Reserve a slot for a server (call in the parent, hand the slot to the server process)."""
        return self.board.register_server()

    def report_loaded(self, slot: int, version: int) -> None:
        self.board.report_loaded(slot, version)

    def servers_loaded(self) -> list[int]:
        return self.board.servers_loaded()

    def servers_at(self, version: int) -> bool:
        return all(v >= version for v in self.servers_loaded())

    def wait_servers(self, version: int, timeout: float = 60.0, poll: float = 0.002) -> bool:
        """Block until every registered server has loaded ``version`` (or newer)."""
        t0 = time.perf_counter()
        while not self.servers_at(version):
            if time.perf_counter() - t0 > timeout:
                return False
            time.sleep(poll)
        return True


def version_of(net) -> int:
    """The version recorded inside a loaded weight file."""
    meta = getattr(net, "meta", {}) or {}
    if "version" not in meta:
        raise ValueError("weights carry no version: they did not come from a ParameterStore")
    return int(meta["version"])
