"""
Replay buffer (step 4): a sliding window over the last ``window`` *games*.

The async system has no iterations, so the unit of insertion is one finished game. Storage
and sampling are inherited unchanged from ``training.buffer.ReplayBuffer`` (positions kept
once, uint8/float16, a random symmetry per sampled position), so a window of W x N games
filled N games at a time samples exactly like the serial loop's window of W iterations.
What is added: the weight version of every position, and lag statistics over the window
and over what was last sampled.

The buffer object is used directly in single-process runs. ``run_replay_process`` wraps it
as a service: finished games arrive on an ingest queue from any number of actors, learners
ask for minibatches over their own pipe (one writer, one reader, no shared lock) and get
ready-to-train float32 arrays back, so sampling and augmentation happen on the service's
core, not the learner's. ``PrefetchSampler`` keeps a few requests in flight so the learner
never waits on the round trip; it plugs into ``Trainer.train`` as the sampler.

The controller lives here (step 5): the service sees every position that enters and every
batch that leaves, so the training budget is a local inequality. With a ``ControllerConfig``
a sample request is answered only when it is owed, in *rounds* (one batch to every connected
learner, or none), so data-parallel learners agree on their step count by construction. The
learner does not ask permission: its request just takes longer when nothing is owed.
"""
from __future__ import annotations

import queue
import time
from collections import deque

import numpy as np

from games.base import Game
from training.buffer import ReplayBuffer
from .channel import Channel, Closed, wait_any
from .controller import Controller, ControllerConfig
from .selfplay import GameRecord
from .stats import Reporter, Stats, hello


INGEST_BATCH = 256     # games taken from the ingest queue per drain before the learners are served again
SELFPLAY_RECENT = 500  # the newest games of the window that the self-play statistics describe

class GameReplayBuffer(ReplayBuffer):
    def __init__(self, game: Game, window: int, augment: bool = True):
        super().__init__(game, window=window, augment=augment)
        self._versions: deque[np.ndarray] = deque(maxlen=window)
        self._vcache: np.ndarray | None = None
        self.games_added = 0
        self.positions_added = 0
        self.last_sampled_versions: np.ndarray | None = None

    # ---------------------------------------------------------------- writing
    def add_game(self, rec: GameRecord) -> None:
        if not rec.samples:
            return
        self.add_iteration(rec.samples)         # one block per game
        self._versions.append(np.asarray(rec.versions, dtype=np.int64))
        self._vcache = None
        self.games_added += 1
        self.positions_added += len(rec.samples)

    # ---------------------------------------------------------------- reading
    @property
    def n_games(self) -> int:
        return len(self._blocks)

    @property
    def versions(self) -> np.ndarray:
        """(N,) weight version behind each position in the window, in storage order."""
        if self._vcache is None:
            self._vcache = np.concatenate(list(self._versions)) if self._versions else np.zeros(0, np.int64)
        return self._vcache

    def sample(self, batch_size: int, rng: np.random.Generator):
        out = super().sample(batch_size, rng)
        self.last_sampled_versions = self.versions[self.last_idx]
        return out

    def lag_stats(self, current_version: int) -> dict:
        v = self.versions
        d = {"positions": int(len(v)), "games": self.n_games,
             "games_added": self.games_added, "positions_added": self.positions_added}
        if len(v):
            age = current_version - v
            d.update(window_age_mean=float(age.mean()), window_age_max=int(age.max()),
                     window_version_min=int(v.min()), window_version_max=int(v.max()))
        s = self.last_sampled_versions
        if s is not None and len(s):
            age = current_version - s
            d.update(sampled_age_mean=float(age.mean()), sampled_age_max=int(age.max()))
        d.update(self.selfplay_stats())
        return d

    def selfplay_stats(self, recent: int = SELFPLAY_RECENT) -> dict:
        """Length and first-player result of the newest ``recent`` games in the window. A game is one
        block whose first value target is the outcome from the first mover's view."""
        blocks = list(self._blocks)[-recent:]
        if not blocks:
            return {}
        z = np.array([float(b[3][0]) for b in blocks])
        return {"selfplay_games": len(blocks), "selfplay_length": float(np.mean([len(b[3]) for b in blocks])),
                "selfplay_first_win": float(np.mean(z > 0)), "selfplay_draw": float(np.mean(z == 0)),
                "selfplay_first_loss": float(np.mean(z < 0))}

    # ---------------------------------------------------------------- persistence
    def state(self) -> dict:
        st = super().state()
        st["versions"] = self.versions.copy()
        st["counters"] = np.array([self.games_added, self.positions_added], dtype=np.int64)
        return st

    def load_state(self, st: dict) -> None:
        super().load_state(st)
        self._versions.clear()
        start = 0
        for n in st["block_sizes"].tolist():
            self._versions.append(np.asarray(st["versions"][start:start + n]))
            start += n
        self._vcache = None
        self.games_added, self.positions_added = (int(x) for x in st.get("counters", [self.n_games, len(self)]))


# ====================================================================== service
class ReplayClient:
    """Learner-side handle on the replay process: one duplex channel (``channel.py``), requests
    answered in order."""

    def __init__(self, channel: Channel):
        self.channel = channel
        self.pending = 0        # sample requests posted but not yet received

    def request(self, batch_size: int) -> None:
        self.channel.send(("sample", batch_size))
        self.pending += 1

    def receive(self):
        out = self.channel.recv()
        self.pending -= 1
        return out

    def sample(self, batch_size: int, rng=None):
        """Blocking round trip (``rng`` is ignored: the service owns the sampling RNG)."""
        self.request(batch_size)
        return self.receive()

    def _call(self, cmd: str, arg=None):
        if self.pending:
            raise RuntimeError(f"{self.pending} sample request(s) still in flight; receive them first")
        self.channel.send((cmd, arg))
        return self.channel.recv()

    def info(self, current_version: int | None = None) -> dict:
        return self._call("info", current_version)

    def published(self, version: int) -> dict:
        """Tell the service (its controller and lag statistics) that ``version`` is the trainer's
        newest; returns ``info(version)``."""
        return self._call("published", version)

    def commit(self, n_games: int) -> dict:
        """Staged mode: wait for ``n_games`` staged games, insert them in index order, and return
        them as fresh arrays ``{obs, policy, mask, z, outcomes}`` (the serial loop's held-out set)."""
        return self._call("commit", n_games)

    def state(self) -> dict:
        return self._call("state")

    def stop(self) -> None:
        """Leave: the service drops this learner (and its pending requests) on the channel's
        close marker."""
        self.channel.close()


class PrefetchSampler:
    """``sample(batch_size, rng)`` for ``Trainer.train`` with ``depth`` requests kept in flight.
    ``plan(steps)`` caps the requests of the coming ``train`` call so that exactly ``steps``
    batches are drawn (no leftover prefetched batch, and the service RNG sequence stays equal
    to a single-process run).

    ``on_wait`` (optional) is called every ``wait_timeout`` seconds while a batch is not there
    yet (the async driver checks its processes are alive and reports); ``t_wait`` accumulates
    that time, which is the learner's idle time: waiting for the budget, i.e. for the actors.
    ``on_sample`` (optional) is called at the top of every ``sample`` (the driver reports).
    ``device`` (optional): hand the minibatch back as tensors on that device instead of numpy
    arrays, so a learner on a GPU gets its batch there and ``Trainer`` (which only does
    ``torch.as_tensor``) is unchanged; ``None`` keeps the arrays, the CPU path as before."""

    def __init__(self, client: ReplayClient, depth: int = 2, on_wait=None, wait_timeout: float = 1.0,
                 stats: Stats | None = None, on_sample=None, device=None):
        self.client, self.depth = client, depth
        self.to_request: int | None = None
        self.on_wait, self.wait_timeout, self.on_sample, self.device = on_wait, wait_timeout, on_sample, device
        # ``wait``: blocked until a minibatch arrives (the learner's idle time); the driver passes
        # its own object so the trainer's t_total and this wait live together
        self.stats = stats if stats is not None else Stats(sections=("wait",), counters=("batches",))

    def plan(self, steps: int) -> None:
        self.to_request = steps

    def sample(self, batch_size: int, rng=None):
        if self.on_sample is not None:
            self.on_sample()
        c = self.client
        while c.pending < self.depth and (self.to_request is None or self.to_request > 0):
            c.request(batch_size)
            if self.to_request is not None:
                self.to_request -= 1
        with self.stats.time("wait"):
            while not c.channel.poll(self.wait_timeout):
                if self.on_wait is not None:
                    self.on_wait()
        self.stats.count("batches")
        batch = c.receive()
        if self.device is None:
            return batch
        import torch
        return tuple(torch.as_tensor(a, device=self.device) for a in batch)


def _fresh_arrays(records: list[GameRecord]) -> dict:
    smps = [s for r in records for s in r.samples]
    return {"obs": np.stack([s.obs for s in smps]).astype(np.float32),
            "policy": np.stack([s.policy for s in smps]).astype(np.float32),
            "mask": np.stack([s.mask for s in smps]),
            "z": np.array([s.value for s in smps], dtype=np.float32),
            "outcomes": np.array([r.outcome for r in records], dtype=np.int64)}


def run_replay_process(game_name: str, window: int, augment: bool, seed: int, ingest_queue,
                       conns: list[Channel], staged: bool = False, poll: float = 0.001,
                       controller: ControllerConfig | None = None, report_queue=None,
                       report_every: float = 1.0, stop_event=None, resume: dict | None = None):
    """Process entry point. ``ingest_queue``: finished ``GameRecord``s from the actors.
    ``conns``: one channel per learner (``channel.py``); a learner leaves by closing its end. ``staged``: hold arriving games until a learner's
    ``commit(n)`` inserts them in index order (sync mode); otherwise insert on arrival.
    ``controller``: grant minibatches on the training budget (see the module docstring);
    without it every sample request is answered at once. ``report_queue``: periodic
    ``Snapshot``s of the buffer and controller counters. ``stop_event``: run until it is set
    (learners come and go); without it, run until the last learner has left. ``resume``:
    ``{"buffer": path of buffer.pt, "controller": counters, "version": v}`` from a checkpoint:
    the window, the sampling RNG (saved with it), the budget counters and the lag reference
    continue from there."""
    from games import make_game
    buf = GameReplayBuffer(make_game(game_name), window, augment)
    rng = np.random.default_rng(seed)
    staging: list[GameRecord] = []
    ctl = Controller(controller) if controller is not None else None
    current_version = 0
    if resume is not None:
        import torch
        st = torch.load(resume["buffer"], weights_only=False)
        buf.load_state(st)
        if "rng" in st:
            rng.bit_generator.state = st["rng"]
        if ctl is not None and resume.get("controller"):
            ctl.load_counters(resume["controller"])
        current_version = int(resume.get("version", 0))
    # sample: drawing minibatches; ingest: taking games off the actors' queue; braked: generation
    # paused by the owed cap (a state: it holds across iterations); rounds: minibatch rounds granted
    stats = Stats(sections=("sample", "ingest"), counters=("rounds",), states=("braked",))
    pending: dict[Channel, deque[int]] = {}       # per learner: queued sample requests awaiting the budget
    rep = Reporter(report_queue, "replay", 0, report_every)
    if report_queue is not None:
        report_queue.put(hello("replay", 0))

    def ingest() -> None:
        # bounded: with many actors on a slow (remote) queue the drain can be refilled as fast as it empties,
        # and the loop would never return to serve the learners (the four-node run livelocked exactly so)
        with stats.time("ingest"):
            for _ in range(INGEST_BATCH):
                try:
                    rec = ingest_queue.get(block=False)
                except queue.Empty:
                    return
                if staged:
                    staging.append(rec)
                else:
                    buf.add_game(rec)
                    if ctl is not None:
                        ctl.on_generated(len(rec.samples))

    def sample(bs: int):
        with stats.time("sample"):
            return buf.sample(bs, rng)

    def info() -> dict:
        d = buf.lag_stats(current_version)
        if ctl is not None:
            d.update(ctl.counters(), generation_blocked=ctl.generation_blocked)
        return d

    def snapshot() -> dict:
        d = {k: v for k, v in info().items() if isinstance(v, (int, float))}
        d.update(stats.snapshot(), pending=sum(len(q) for q in pending.values()))
        return d

    def grant() -> None:
        """One round: every live learner has a request queued and the budget covers them all."""
        if ctl is None or not live or not all(pending.get(c) for c in live):
            return
        need = sum(pending[c][0] for c in live)
        if ctl.samples_owed < need or len(buf) < max(ctl.cfg.min_positions, 1):
            return
        for c in list(live):
            bs = pending[c].popleft()
            try:
                c.send(sample(bs))
            except Closed:
                drop(c)
                continue
            ctl.on_consumed(bs)
        stats.count("rounds")

    def drop(c: Channel) -> None:
        """A learner left: forget it and its queued requests."""
        live.remove(c)
        pending.pop(c, None)

    live = list(conns)
    running = (lambda: not stop_event.is_set()) if stop_event is not None else (lambda: bool(live))
    with stats.run():
        while running():
            rep.maybe(snapshot)
            braked = ctl is not None and ctl.generation_blocked
            stats.state("braked", braked)
            if not braked:
                ingest()
            for c in wait_any(live, timeout=poll):
                try:
                    cmd, arg = c.recv()
                    if cmd == "sample":
                        if ctl is None:
                            c.send(sample(arg))
                        else:
                            pending.setdefault(c, deque()).append(arg)
                    elif cmd == "info":
                        if arg is not None:
                            current_version = arg
                        c.send(info())
                    elif cmd == "published":
                        current_version = arg
                        if ctl is not None:
                            ctl.on_published(arg)
                        c.send(info())
                    elif cmd == "commit":
                        while len(staging) < arg:
                            time.sleep(poll)
                            ingest()
                        staging.sort(key=lambda r: r.index)
                        batch, staging[:] = staging[:arg], staging[arg:]
                        for r in batch:
                            buf.add_game(r)
                        c.send(_fresh_arrays(batch))
                    elif cmd == "state":
                        c.send({**buf.state(), "rng": rng.bit_generator.state})
                    else:
                        raise ValueError(f"unknown replay command {cmd!r}")
                except Closed:                  # the learner left (closed its end, or died): seen on
                    drop(c)                     # its receive, or on an answer sent into its closed end
            grant()
    rep.final(snapshot)
