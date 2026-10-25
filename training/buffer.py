"""
Replay buffer: a sliding window over the last ``window`` self-play iterations.

Why a window: training only on the newest iteration gives a tiny, oscillating
dataset; keeping everything forever keeps targets produced by a much weaker
player. The window drops stale games while keeping enough data to fit on.

Storage is compact: each position is kept **once** (no materialised symmetric
copies), observations as uint8 (all planes are 0/1), policies as float16. The
8-fold (or 2-fold) symmetry augmentation is applied *when a minibatch is
sampled*: every sample gets a random symmetry via precomputed index maps, so
the training signal equals that of the augmented set at 1/8 of the memory.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from games.base import Game


@dataclass
class Sample:
    obs: np.ndarray      # game.encode(state), mover's view
    policy: np.ndarray   # MCTS visit distribution over actions (training target)
    mask: np.ndarray     # legal moves (bool), used to mask the policy loss
    value: float         # z = outcome * state.player: final result for the mover


def symmetry_index_maps(game: Game) -> tuple[np.ndarray, np.ndarray]:
    """(obs_perms (S, prod(obs_shape)), action_perms (S, A)): ``flat_obs[obs_perms[k]]`` is the
    k-th symmetric copy of a flattened observation, same for actions. Derived generically by
    pushing index arrays through ``game.symmetries``."""
    obs_shape = game.encode(game.initial_state()).shape
    n = int(np.prod(obs_shape))
    idx_obs = np.arange(n, dtype=np.float64).reshape(obs_shape)
    idx_pol = np.arange(game.action_size, dtype=np.float64)
    pairs = game.symmetries(idx_obs, idx_pol)
    obs_perms = np.stack([o.reshape(-1).astype(np.int64) for o, _ in pairs])
    act_perms = np.stack([p.astype(np.int64) for _, p in pairs])
    return obs_perms, act_perms


class ReplayBuffer:
    def __init__(self, game: Game, window: int = 10, augment: bool = True):
        self.game = game
        self.window = window
        self.augment = augment
        self.obs_shape = game.encode(game.initial_state()).shape
        self.obs_perms, self.act_perms = symmetry_index_maps(game)
        self.n_sym = len(self.obs_perms) if augment else 1
        self._blocks: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=window)
        self._cache: tuple | None = None   # concatenated view, rebuilt lazily after add_iteration
        self._samples_since_add = 0
        self.last_idx: np.ndarray | None = None   # positions drawn by the last sample() (for lag accounting)

    # ---------------------------------------------------------------- writing
    def add_iteration(self, samples: list[Sample]) -> None:
        if not samples:
            return
        obs = np.stack([s.obs for s in samples]).reshape(len(samples), -1).astype(np.uint8)
        pol = np.stack([s.policy for s in samples]).astype(np.float16)
        mask = np.stack([s.mask for s in samples]).astype(bool)
        z = np.array([s.value for s in samples], dtype=np.float32)
        self._blocks.append((obs, pol, mask, z))
        self._cache = None
        self._samples_since_add = 0

    # ---------------------------------------------------------------- reading
    def _all(self):
        if self._cache is None:
            self._cache = tuple(np.concatenate([b[i] for b in self._blocks]) for i in range(4))
        return self._cache

    def _gather(self, idx: np.ndarray):
        """Rows ``idx`` (flat indices in storage order) of the four arrays.

        Uses the concatenated cache when it exists or when the buffer has been sampled a few
        times without an insertion (the serial loop: one concatenation per iteration). When
        games arrive between samples (the async replay process) the cache would be rebuilt for
        every batch, O(buffer) per sample, so the rows are gathered block by block instead."""
        if self._cache is None and self._samples_since_add >= 4:
            self._all()
        if self._cache is not None:
            return tuple(a[idx] for a in self._cache)
        blocks = list(self._blocks)
        sizes = np.fromiter((len(b[3]) for b in blocks), dtype=np.int64, count=len(blocks))
        ends = np.cumsum(sizes)
        blk = np.searchsorted(ends, idx, side="right")
        local = idx - (ends[blk] - sizes[blk])
        out = [np.empty((len(idx), *blocks[0][a].shape[1:]), blocks[0][a].dtype) for a in range(4)]
        for b in np.unique(blk):
            sel = np.flatnonzero(blk == b)
            rows = local[sel]
            for a in range(4):
                out[a][sel] = blocks[b][a][rows]
        return tuple(out)

    def __len__(self) -> int:
        """Distinct positions in the window (symmetric copies are not counted)."""
        return sum(len(b[3]) for b in self._blocks)

    @property
    def n_distinct(self) -> int:
        return len(self)

    @property
    def n_iterations(self) -> int:
        return len(self._blocks)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for b in self._blocks for a in b)

    def sample(self, batch_size: int, rng: np.random.Generator):
        """A minibatch (obs float32 (B, *obs_shape), policy float32, mask bool, z float32), each
        position under a random symmetry when ``augment`` is on."""
        n = len(self)
        idx = rng.integers(0, n, size=batch_size)   # with replacement; the batch is never capped by n
        self.last_idx = idx
        self._samples_since_add += 1
        o, p, m, z = self._gather(idx)
        if self.augment:
            k = rng.integers(0, self.n_sym, size=len(idx))
            rows = np.arange(len(idx))[:, None]
            o = o[rows, self.obs_perms[k]]
            p = p[rows, self.act_perms[k]]
            m = m[rows, self.act_perms[k]]
        return (o.reshape(len(idx), *self.obs_shape).astype(np.float32), p.astype(np.float32), m, z)

    def arrays(self):
        """Raw (un-augmented) contents: obs float32 (N, *obs_shape), policy float32, mask, z."""
        obs, pol, mask, z = self._all()
        return obs.reshape(len(z), *self.obs_shape).astype(np.float32), pol.astype(np.float32), mask, z

    # ---------------------------------------------------------------- persistence (resume)
    def state(self) -> dict:
        obs, pol, mask, z = self._all() if self._blocks else (np.zeros((0, int(np.prod(self.obs_shape))), np.uint8),
                                                             np.zeros((0, self.game.action_size), np.float16),
                                                             np.zeros((0, self.game.action_size), bool), np.zeros(0, np.float32))
        return {"obs": obs, "policy": pol, "mask": mask, "z": z,
                "block_sizes": np.array([len(b[3]) for b in self._blocks], dtype=np.int64)}

    def load_state(self, st: dict) -> None:
        self._blocks.clear()
        start = 0
        for n in st["block_sizes"].tolist():
            sl = slice(start, start + n)
            self._blocks.append((np.asarray(st["obs"][sl]), np.asarray(st["policy"][sl]),
                                 np.asarray(st["mask"][sl]), np.asarray(st["z"][sl])))
            start += n
        self._cache = None
        self._samples_since_add = 0
