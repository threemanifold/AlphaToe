"""
Replay buffer: a sliding window over the last ``window`` self-play iterations.

Why a window: training only on the newest iteration gives a tiny, oscillating
dataset; keeping everything forever keeps targets produced by a much weaker
player. The window drops stale games while keeping enough data to fit on.

Samples are augmented with ``game.symmetries`` when added.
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


class ReplayBuffer:
    def __init__(self, game: Game, window: int = 10, augment: bool = True):
        self.game = game
        self.window = window
        self.augment = augment
        self._iters: deque[list[Sample]] = deque(maxlen=window)
        self._raw: deque[int] = deque(maxlen=window)   # distinct positions per iteration (before symmetries)

    def add_iteration(self, samples: list[Sample]) -> None:
        out: list[Sample] = []
        for s in samples:
            if self.augment:
                # symmetries() permutes (obs, policy); run it on the mask as well so the three stay aligned
                for (o, p), (_, m) in zip(self.game.symmetries(s.obs, s.policy),
                                          self.game.symmetries(s.obs, s.mask.astype(np.float32))):
                    out.append(Sample(o, p, m > 0.5, s.value))
            else:
                out.append(s)
        self._iters.append(out)
        self._raw.append(len(samples))

    def __len__(self) -> int:
        return sum(len(it) for it in self._iters)

    @property
    def n_iterations(self) -> int:
        return len(self._iters)

    @property
    def n_distinct(self) -> int:
        """Positions in the window before symmetry augmentation."""
        return sum(self._raw)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(obs, policies, masks, values) stacked over the whole window."""
        flat = [s for it in self._iters for s in it]
        obs = np.stack([s.obs for s in flat]).astype(np.float32)
        pol = np.stack([s.policy for s in flat]).astype(np.float32)
        mask = np.stack([s.mask for s in flat]).astype(bool)
        val = np.array([s.value for s in flat], dtype=np.float32)
        return obs, pol, mask, val
