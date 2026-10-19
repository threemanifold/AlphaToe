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
"""
from __future__ import annotations

import queue
import time
from collections import deque
from multiprocessing.connection import Connection, wait

import numpy as np

from games.base import Game
from training.buffer import ReplayBuffer
from .selfplay import GameRecord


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
        return d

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
    """Learner-side handle on the replay process: one duplex pipe, requests answered in order."""

    def __init__(self, conn: Connection):
        self.conn = conn
        self.pending = 0        # sample requests posted but not yet received

    def request(self, batch_size: int) -> None:
        self.conn.send(("sample", batch_size))
        self.pending += 1

    def receive(self):
        out = self.conn.recv()
        self.pending -= 1
        return out

    def sample(self, batch_size: int, rng=None):
        """Blocking round trip (``rng`` is ignored: the service owns the sampling RNG)."""
        self.request(batch_size)
        return self.receive()

    def _call(self, cmd: str, arg=None):
        if self.pending:
            raise RuntimeError(f"{self.pending} sample request(s) still in flight; receive them first")
        self.conn.send((cmd, arg))
        return self.conn.recv()

    def info(self, current_version: int | None = None) -> dict:
        return self._call("info", current_version)

    def commit(self, n_games: int) -> dict:
        """Staged mode: wait for ``n_games`` staged games, insert them in index order, and return
        them as fresh arrays ``{obs, policy, mask, z, outcomes}`` (the serial loop's held-out set)."""
        return self._call("commit", n_games)

    def state(self) -> dict:
        return self._call("state")

    def stop(self) -> None:
        self.conn.send(("stop", None))
        self.conn.close()


class PrefetchSampler:
    """``sample(batch_size, rng)`` for ``Trainer.train`` with ``depth`` requests kept in flight.
    ``plan(steps)`` caps the requests of the coming ``train`` call so that exactly ``steps``
    batches are drawn (no leftover prefetched batch, and the service RNG sequence stays equal
    to a single-process run)."""

    def __init__(self, client: ReplayClient, depth: int = 2):
        self.client, self.depth = client, depth
        self.to_request: int | None = None

    def plan(self, steps: int) -> None:
        self.to_request = steps

    def sample(self, batch_size: int, rng=None):
        c = self.client
        while c.pending < self.depth and (self.to_request is None or self.to_request > 0):
            c.request(batch_size)
            if self.to_request is not None:
                self.to_request -= 1
        return c.receive()


def _fresh_arrays(records: list[GameRecord]) -> dict:
    smps = [s for r in records for s in r.samples]
    return {"obs": np.stack([s.obs for s in smps]).astype(np.float32),
            "policy": np.stack([s.policy for s in smps]).astype(np.float32),
            "mask": np.stack([s.mask for s in smps]),
            "z": np.array([s.value for s in smps], dtype=np.float32),
            "outcomes": np.array([r.outcome for r in records], dtype=np.int64)}


def run_replay_process(game_name: str, window: int, augment: bool, seed: int, ingest_queue,
                       conns: list[Connection], staged: bool = False, poll: float = 0.001):
    """Process entry point. ``ingest_queue``: finished ``GameRecord``s from the actors.
    ``conns``: one pipe end per learner. ``staged``: hold arriving games until a learner's
    ``commit(n)`` inserts them in index order (sync mode); otherwise insert on arrival."""
    from games import make_game
    buf = GameReplayBuffer(make_game(game_name), window, augment)
    rng = np.random.default_rng(seed)
    staging: list[GameRecord] = []

    def ingest() -> None:
        while True:
            try:
                rec = ingest_queue.get(block=False)
            except queue.Empty:
                return
            if staged:
                staging.append(rec)
            else:
                buf.add_game(rec)

    live = list(conns)
    while live:
        ingest()
        for c in wait(live, timeout=poll):
            try:
                cmd, arg = c.recv()
            except EOFError:
                live.remove(c)
                continue
            if cmd == "sample":
                c.send(buf.sample(arg, rng))
            elif cmd == "info":
                c.send(buf.lag_stats(arg if arg is not None else 0))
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
                c.send(buf.state())
            elif cmd == "stop":
                live.remove(c)
            else:
                raise ValueError(f"unknown replay command {cmd!r}")
