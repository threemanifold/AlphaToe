"""
Controller (step 4): the bookkeeping that keeps generation and training in step.

Pure state, no process. Two counters and two bounds:

* ``samples_consumed = replay_ratio x positions_generated`` is the training budget. The
  trainer may take a step only while it is owed at least one batch; otherwise it waits for
  games. In the serial loop the ratio is ``passes x window`` (steps are computed over the
  whole window every iteration).
* ``trainer_version - actor_version <= max_version_lag`` is the generation bound. Actors
  holding weights older than that stop until they have reloaded. ``None`` = unbounded.

Two optional guards for the free-running driver: ``min_positions`` holds the trainer until
the buffer has something to learn from, and ``max_owed_batches`` is the brake on the other
side: when the trainer falls that far behind the budget, generation pauses (the replay
process stops taking games, the actors block on the full ingest queue) so positions do not
leave the window under-trained. Samples are counted when they are granted, so a learner
that keeps a few batches prefetched is a few batches ahead of the count; deliberate and small.

The synchronous loop is a *phasing* of the same components (play N games, then train, then
publish), not a value of these bounds: its data staleness is set by the window, its
generation lag is zero because actors never play while the trainer trains.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ControllerConfig:
    replay_ratio: float                 # samples consumed per position generated -- not elastic, should be constant across runs
    batch_size: int
    max_version_lag: int | None = None  # actors may be at most this many versions behind the trainer
    min_positions: int = 0              # the trainer waits until the buffer holds this many positions
    max_owed_batches: int | None = None # generation pauses while the trainer is this many batches behind


class Controller:
    def __init__(self, cfg: ControllerConfig):
        self.cfg = cfg
        self.positions_generated = 0
        self.samples_consumed = 0
        self.trainer_version = 0

    # ------------------------------------------------------------------ events
    def on_generated(self, n_positions: int) -> None:
        self.positions_generated += n_positions

    def on_consumed(self, n_samples: int) -> None:
        self.samples_consumed += n_samples

    def on_published(self, version: int) -> None:
        self.trainer_version = version

    # ------------------------------------------------------------------ decisions
    @property
    def samples_owed(self) -> float:
        return self.cfg.replay_ratio * self.positions_generated - self.samples_consumed

    def steps_available(self) -> int:
        """Gradient steps the trainer may take right now."""
        return max(0, int(self.samples_owed // self.cfg.batch_size))

    def trainer_may_step(self) -> bool:
        return self.steps_available() >= 1

    @property
    def generation_blocked(self) -> bool:
        """True while the trainer is more than ``max_owed_batches`` behind the budget."""
        cap = self.cfg.max_owed_batches
        return cap is not None and self.samples_owed > cap * self.cfg.batch_size

    def load_counters(self, d: dict) -> None:
        """Resume from ``counters()`` of a checkpoint (the owed balance continues)."""
        self.positions_generated = int(d["positions_generated"])
        self.samples_consumed = int(d["samples_consumed"])
        self.trainer_version = int(d["trainer_version"])

    def counters(self) -> dict:
        return {"positions_generated": self.positions_generated, "samples_consumed": self.samples_consumed,
                "samples_owed": float(self.samples_owed), "trainer_version": self.trainer_version}

    def actor_may_generate(self, actor_version: int) -> bool:
        lag = self.cfg.max_version_lag
        return lag is None or self.trainer_version - actor_version <= lag

    # ------------------------------------------------------------------ sync mode
    @staticmethod
    def sync_steps(n_distinct: int, passes: float, batch_size: int, min_steps: int = 0,
                   steps: int | None = None) -> int:
        """The serial loop's step count for one iteration: ``passes`` over the window, floored
        at ``min_steps``; ``steps`` overrides."""
        if steps is not None:
            return steps
        return max(min_steps, round(passes * n_distinct / batch_size))
