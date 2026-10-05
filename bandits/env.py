from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Bandit:
    """k-armed bandit with Gaussian or Bernoulli rewards.

    * ``kind="gaussian"``: reward ~ N(mean_a, std^2)
    * ``kind="bernoulli"``: reward ~ Bernoulli(mean_a), means in [0, 1]
    * ``drift > 0`` makes the problem non-stationary: every pull every mean
      takes a N(0, drift^2) random-walk step (clipped to [0, 1] for Bernoulli).
    """

    means: np.ndarray
    kind: str = "gaussian"
    std: float = 1.0
    drift: float = 0.0
    seed: int | None = None
    rng: np.random.Generator = field(init=False, repr=False)
    _initial_means: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.means = np.asarray(self.means, dtype=float)
        if self.kind not in ("gaussian", "bernoulli"):
            raise ValueError(f"unknown kind {self.kind!r}")
        self._initial_means = self.means.copy()
        self.rng = np.random.default_rng(self.seed)

    @classmethod
    def random(cls, k: int = 10, kind: str = "gaussian", seed: int | None = None, **kw) -> "Bandit":
        """Sutton & Barto style testbed: Gaussian means ~ N(0,1), or Bernoulli means ~ U(0,1)."""
        rng = np.random.default_rng(seed)
        means = rng.normal(0, 1, k) if kind == "gaussian" else rng.uniform(0, 1, k)
        return cls(means=means, kind=kind, seed=None if seed is None else seed + 1, **kw)

    @property
    def k(self) -> int:
        return len(self.means)

    @property
    def optimal_arm(self) -> int:
        return int(np.argmax(self.means))

    @property
    def optimal_mean(self) -> float:
        return float(self.means.max())

    def pull(self, arm: int) -> float:
        if not 0 <= arm < self.k:
            raise IndexError(arm)
        if self.kind == "gaussian":
            r = self.rng.normal(self.means[arm], self.std)
        else:
            r = float(self.rng.random() < self.means[arm])
        if self.drift:
            self.means = self.means + self.rng.normal(0, self.drift, self.k)
            if self.kind == "bernoulli":
                self.means = np.clip(self.means, 0, 1)
        return float(r)

    def reset(self) -> None:
        self.means = self._initial_means.copy()
        self.rng = np.random.default_rng(self.seed)

    def reward_range(self) -> tuple[float, float]:
        """Plausible plotting range for rewards / estimates."""
        if self.kind == "bernoulli":
            return 0.0, 1.0
        lo, hi = self.means.min() - 2 * self.std, self.means.max() + 2 * self.std
        return float(min(lo, -1)), float(max(hi, 1))
