"""
Periodic statistics (step 5): every process emits a cumulative snapshot on a timer.

Emission is time based, checked at the top of each process's own loop: the loops run at
rates that differ by orders of magnitude and vary with load (an idle server round takes
microseconds), so "every n steps" would give every process a different, load-dependent
cadence; and a process blocked in a wait does not step at all, so its stall would be
invisible. Every blocking wait in the system is therefore bounded by the report period.

Snapshots carry *cumulative* counters and a timestamp, never deltas: a collector differences
consecutive snapshots, so a lost or late message changes resolution but no total, and a
steady-state measurement is just two snapshots per process with everything else discarded.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Callable


@dataclass
class Snapshot:
    kind: str                   # "actor", "server", "replay", "trainer"
    id: int
    t: float                    # wall-clock time of the snapshot
    data: dict[str, Any]        # cumulative counters (numbers only)
    final: bool = False         # the process's last snapshot


def counters(obj) -> dict[str, Any]:
    """A dataclass of counters as a plain dict of numbers (lists and nested objects dropped)."""
    d = asdict(obj) if is_dataclass(obj) else dict(obj)
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class Reporter:
    """Emits ``Snapshot``s for one process onto ``sink`` every ``every`` seconds.

    ``maybe(data_fn)`` is called at the top of the process loop; ``final(data_fn)`` once at the
    end. ``sink`` is anything with ``put``; ``None`` disables reporting (all calls no-ops)."""

    def __init__(self, sink, kind: str, id: int, every: float = 1.0):
        self.sink, self.kind, self.id, self.every = sink, kind, id, every
        self._next = time.time() + every if sink is not None else float("inf")

    @property
    def enabled(self) -> bool:
        return self.sink is not None

    def maybe(self, data_fn: Callable[[], dict[str, Any]]) -> bool:
        now = time.time()
        if now < self._next:
            return False
        self.sink.put(Snapshot(self.kind, self.id, now, data_fn()))
        self._next = now + self.every
        return True

    def final(self, data_fn: Callable[[], dict[str, Any]]) -> None:
        if self.sink is not None:
            self.sink.put(Snapshot(self.kind, self.id, time.time(), data_fn(), final=True))


class StatsLog:
    """Collects snapshots (in the driver) and answers rate questions over a time window."""

    def __init__(self):
        self.snapshots: list[Snapshot] = []

    def add(self, s: Snapshot) -> None:
        self.snapshots.append(s)

    def drain(self, q, timeout: float = 0.0) -> int:
        """Move everything currently on queue ``q`` into the log; returns the count."""
        import queue
        n = 0
        while True:
            try:
                self.add(q.get(block=timeout > 0, timeout=timeout or None))
                n += 1
                timeout = 0.0
            except queue.Empty:
                return n

    def of(self, kind: str, id: int | None = None) -> list[Snapshot]:
        return [s for s in self.snapshots if s.kind == kind and (id is None or s.id == id)]

    def ids(self, kind: str) -> list[int]:
        return sorted({s.id for s in self.snapshots if s.kind == kind})

    def latest(self, kind: str, id: int) -> Snapshot | None:
        ss = self.of(kind, id)
        return ss[-1] if ss else None

    def window(self, kind: str, id: int, t0: float, t1: float) -> dict[str, float] | None:
        """Per-process counter deltas between the last snapshot at or before ``t0`` and the last
        one at or before ``t1`` (``None`` if either edge has no snapshot). ``dt`` is included."""
        ss = self.of(kind, id)
        a = [s for s in ss if s.t <= t0]
        b = [s for s in ss if s.t <= t1]
        if not a or not b or a[-1] is b[-1]:
            return None
        a, b = a[-1], b[-1]
        d = {k: b.data[k] - a.data.get(k, 0) for k in b.data if isinstance(b.data[k], (int, float))}
        d["dt"] = b.t - a.t
        return d

    def window_all(self, kind: str, t0: float, t1: float) -> dict[str, float] | None:
        """Counter deltas summed over all processes of ``kind``; ``dt`` is the mean window length."""
        ws = [w for w in (self.window(kind, i, t0, t1) for i in self.ids(kind)) if w is not None]
        if not ws:
            return None
        out = {k: sum(w.get(k, 0) for w in ws) for k in ws[0]}
        out["dt"] = out["dt"] / len(ws)
        out["n"] = len(ws)
        return out

    def dump(self, path) -> None:
        with open(path, "w") as f:
            for s in self.snapshots:
                f.write(json.dumps(asdict(s)) + "\n")

    @classmethod
    def load(cls, path) -> "StatsLog":
        log = cls()
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                log.add(Snapshot(**d))
        return log
