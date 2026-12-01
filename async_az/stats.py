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

Timing (step 6): every process keeps one ``Stats`` with declared *sections* and *counters*.
A section is timed with ``with stats.time("eval"):``; sections may nest and are exclusive
(a parent's seconds exclude its children), so the sections of a process plus the untimed
remainder partition its ``t_total`` (``with stats.run():`` around the main loop). Durations
come from ``perf_counter`` (monotonic, per process); snapshot timestamps from ``time.time``
(the wall clock, the only one comparable across processes). The clock is a constructor
argument: a GPU section will record device events behind the same ``with``.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable


@dataclass
class Snapshot:
    kind: str                   # "actor", "server", "replay", "trainer"
    id: int
    t: float                    # wall-clock time of the snapshot
    data: dict[str, Any]        # cumulative counters (numbers only)
    final: bool = False         # the process's last snapshot


class _Section:
    """Handle for one declared section; ``with stats.time(name):`` enters it."""
    __slots__ = ("_stats", "name", "_book_as", "_t0", "_child")

    def __init__(self, stats: "Stats", name: str):
        self._stats, self.name, self._book_as = stats, name, None
        self._t0: float | None = None
        self._child = 0.0

    def rename(self, name: str) -> None:
        """Book the open section under ``name`` instead (decided after the fact, e.g. a server
        round that turned out empty is ``idle`` rather than ``io``)."""
        if name not in self._stats.seconds:
            raise KeyError(f"undeclared section {name!r}")
        self._book_as = name

    def __enter__(self) -> "_Section":
        if self._t0 is not None:
            raise RuntimeError(f"section {self.name!r} entered while open")
        self._t0, self._child = self._stats.clock(), 0.0
        self._stats._open.append(self)
        return self

    def __exit__(self, *exc) -> bool:
        st = self._stats
        elapsed = st.clock() - self._t0
        st._open.pop()
        st.seconds[self._book_as or self.name] += elapsed - self._child
        if st._open:
            st._open[-1]._child += elapsed
        self._t0, self._book_as = None, None
        return False

    def _open_seconds(self, until: float) -> float:
        """Exclusive seconds so far of an open section: from its start until ``until`` (now, or
        the start of the open child nested inside it), minus the children already finished."""
        return until - self._t0 - self._child


class _Run:
    __slots__ = ("_stats",)

    def __init__(self, stats: "Stats"):
        self._stats = stats

    def __enter__(self):
        st = self._stats
        if st._run_t0 is not None:
            raise RuntimeError("run() entered while running")
        st._run_t0 = st.clock()

    def __exit__(self, *exc) -> bool:
        st = self._stats
        st.t_total += st.clock() - st._run_t0
        st._run_t0 = None
        return False


class Stats:
    """Declared sections (seconds) and counters of one process, read as ``stats.t_eval`` /
    ``stats.states``; ``snapshot()`` is a flat dict of all of them, including the elapsed part
    of any open section and run, so a snapshot taken mid-wait is right.

    Sections nest exclusively and partition ``t_total`` together with the untimed remainder
    (an actor's search work, a trainer's stepping). A section cannot be re-entered while open.

    A *state* is a condition that holds across loop iterations (generation braked) while
    sections run inside it; ``state(name, flag)`` opens it on the rising edge and closes it on
    the falling edge. Its seconds (``on_<name>``) overlap sections and are outside the
    partition."""

    def __init__(self, sections: Iterable[str] = (), counters: Iterable[str] = (), states: Iterable[str] = (),
                 clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.seconds: dict[str, float] = {name: 0.0 for name in sections}
        self.counts: dict[str, int] = {name: 0 for name in counters}
        self.on_seconds: dict[str, float] = {name: 0.0 for name in states}
        self.t_total = 0.0
        self._sections = {name: _Section(self, name) for name in self.seconds}
        self._open: list[_Section] = []
        self._run_t0: float | None = None
        self._state_t0: dict[str, float | None] = {name: None for name in self.on_seconds}
        if "total" in self.seconds:
            raise ValueError("'total' is reserved")

    def time(self, name: str) -> _Section:
        return self._sections[name]

    def run(self) -> _Run:
        """``with stats.run():`` accumulates ``t_total`` (inclusive); may be entered repeatedly."""
        return _Run(self)

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] += n

    def shift(self, src: str, dst: str, seconds: float) -> None:
        """Move ``seconds`` already booked under ``src`` to ``dst`` (both declared): for a part of a
        closed section that turns out to belong elsewhere, e.g. the time a server round spent
        blocked for its first request is ``wait``, not ``io``."""
        if src not in self.seconds or dst not in self.seconds:
            raise KeyError(f"undeclared section {src!r} or {dst!r}")
        self.seconds[src] -= seconds
        self.seconds[dst] += seconds

    def state(self, name: str, on: bool) -> None:
        """Declare the current value of a state; only the edges cost a clock read."""
        t0 = self._state_t0[name]
        if on and t0 is None:
            self._state_t0[name] = self.clock()
        elif not on and t0 is not None:
            self.on_seconds[name] += self.clock() - t0
            self._state_t0[name] = None

    def __getattr__(self, name: str):
        d = self.__dict__
        if "counts" in d and name in d["counts"]:
            return d["counts"][name]
        if name.startswith("t_") and "seconds" in d and name[2:] in d["seconds"]:
            return d["seconds"][name[2:]]
        if name.startswith("on_") and "on_seconds" in d and name[3:] in d["on_seconds"]:
            return d["on_seconds"][name[3:]]
        raise AttributeError(name)

    def snapshot(self) -> dict[str, Any]:
        now = self.clock()
        d: dict[str, Any] = dict(self.counts)
        d.update({f"t_{k}": v for k, v in self.seconds.items()})
        for sec, inner in zip(self._open, self._open[1:] + [None]):
            d[f"t_{sec._book_as or sec.name}"] += sec._open_seconds(now if inner is None else inner._t0)
        d["t_total"] = self.t_total + (now - self._run_t0 if self._run_t0 is not None else 0.0)
        for k, v in self.on_seconds.items():
            t0 = self._state_t0[k]
            d[f"on_{k}"] = v + (now - t0 if t0 is not None else 0.0)
        return d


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


def hello(role: str, id: int, device: str | None = None) -> tuple:
    """A process's one-time ``("hello", id, identity)`` message for the driver: where it runs and,
    for a role holding a model, the device it actually got (after ``CUDA_VISIBLE_DEVICES`` and
    Ray's placement, which the configured device map does not show)."""
    import os
    import platform
    import socket
    d: dict[str, Any] = {"role": role, "id": id, "host": socket.gethostname(), "pid": os.getpid()}
    if device is not None:
        import torch
        dev = torch.device(device)
        d.update(device=str(device), torch=torch.__version__)
        if dev.type == "cuda":
            uuid = getattr(torch.cuda.get_device_properties(dev), "uuid", None)   # the physical GPU (cuda:0 is per process)
            d.update(device_name=torch.cuda.get_device_name(dev), cuda=torch.version.cuda,
                     gpu=str(uuid) if uuid is not None else None)
        elif dev.type == "mps":
            d["device_name"] = "Apple MPS"
        else:
            d["device_name"] = f"cpu {platform.machine()}"
    return ("hello", id, d)


class StatsLog:
    """Collects snapshots (in the driver) and answers rate questions over a time window."""

    def __init__(self):
        self.snapshots: list[Snapshot] = []

    def add(self, s: Snapshot) -> None:
        self.snapshots.append(s)

    put = add        # a ``StatsLog`` can be a ``Reporter`` sink directly (the driver's own trainer)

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

    def at(self, kind: str, id: int, t: float) -> Snapshot | None:
        """The last snapshot of that process at or before ``t``."""
        ss = [s for s in self.of(kind, id) if s.t <= t]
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
