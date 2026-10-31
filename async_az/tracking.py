"""
What the driver reports, and to whom. Three streams leave the driver, each with its own x-axis:

    cycle   one row per published version (losses, replay, controller, self-play)      x: step
    perf    the probe over a rolling window, every ``perf_every`` seconds              x: elapsed
    arena   one row per (measured version, opponent), from the arena child             x: version

plus ``hello``: every process's identity (host, the device it actually got), once per segment.

A ``Sink`` consumes them; ``LocalSink`` keeps them next to the run (``metrics.jsonl``,
``perf.jsonl``, ``roles.jsonl``; the arena writes ``arena.jsonl`` itself), and an experiment
tracker is just another sink. ``TrackingConfig`` holds the knobs of the reporting only: it is not part of
``AsyncConfig``, which describes the run and is checked on resume, so changing how a run is
watched never makes it a different run.

Perf rows are on a timer, not per version: a version can take a few seconds (less than two
snapshot periods), and a probe over so short a window is mostly aliasing. The window is the
knob; any other window is a post-hoc ``probe`` over the saved ``snapshots.jsonl``. A window ends
``SETTLE`` seconds before the row is made, so the snapshots taken before its end have arrived and
the row equals that post-hoc probe.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .probe import flatten, probe
from .stats import StatsLog

SETTLE = 1.0                         # seconds between a perf window's end and the row (snapshots in flight)


@dataclass
class TrackingConfig:
    perf_every: float = 30.0         # seconds between perf rows
    perf_window: float = 60.0        # each perf row's probe window (ending ``SETTLE`` s before the row)
    wandb_project: str | None = None # log to this W&B project too (``wandb_sink.py``); None: local files only
    wandb_entity: str | None = None
    wandb_group: str | None = None   # default: the game
    wandb_tags: tuple[str, ...] = field(default_factory=tuple)


class Sink:
    """The driver's report consumer; every method is optional. ``start`` gets the publisher's
    ready record (``describe``, ``n_params``) once the runtime is up."""

    def start(self, info: dict) -> None: ...
    def hello(self, role: dict) -> None: ...
    def cycle(self, row: dict) -> None: ...
    def perf(self, row: dict) -> None: ...
    def arena(self, row: dict) -> None: ...
    def close(self) -> None: ...


class LocalSink(Sink):
    """``metrics.jsonl``, ``perf.jsonl`` and ``roles.jsonl`` in the run directory; ``segment``
    counts the run's resumes (0 for the first segment), so the roles of every segment are kept
    apart."""

    def __init__(self, out_dir: Path, segment: int = 0):
        self.out_dir, self.segment = Path(out_dir), segment

    def _append(self, name: str, row: dict) -> None:
        with open(self.out_dir / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    def hello(self, role: dict) -> None:
        self._append("roles.jsonl", {"segment": self.segment, **role})

    def cycle(self, row: dict) -> None:
        self._append("metrics.jsonl", row)

    def perf(self, row: dict) -> None:
        self._append("perf.jsonl", row)


def perf_row(log: StatsLog, t1: float, window: float, t_start: float, version: int, step: int) -> dict | None:
    """The probe over ``[t1 - window, t1]`` as one flat row, or ``None`` while no process has
    snapshots at both edges (the first ``window`` seconds of a segment)."""
    p = probe(log, t1 - window, t1)
    if not p.kinds:
        return None
    return {"elapsed": t1 - t_start, "t0": t1 - window, "t1": t1, "version": version, "step": step, **flatten(p)}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def truncate_jsonl(path: Path, keep: Callable[[dict], bool]) -> None:
    """Rewrite a JSON-lines file with only the rows ``keep`` accepts (resume: drop the rows after
    the checkpoint, which the resumed run reports again)."""
    if path.exists():
        path.write_text("".join(json.dumps(r) + "\n" for r in read_jsonl(path) if keep(r)))
