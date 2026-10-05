from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env import Bandit
from .policies import BanditPolicy


@dataclass
class Result:
    arms: np.ndarray        # (T,) chosen arm
    rewards: np.ndarray     # (T,)
    optimal: np.ndarray     # (T,) bool: was the chosen arm optimal at that step
    regret: np.ndarray      # (T,) cumulative pseudo-regret sum(optimal_mean - mean[arm])
    policy_name: str

    @property
    def avg_reward(self) -> np.ndarray:
        return np.cumsum(self.rewards) / np.arange(1, len(self.rewards) + 1)


def run(bandit: Bandit, policy: BanditPolicy, steps: int = 1000, on_step: Callable | None = None) -> Result:
    """Play ``steps`` pulls. ``on_step(t, arm, reward, stats)`` is called after each pull
    (used by the live visualizer)."""
    bandit.reset()
    policy.reset(bandit.k)
    arms = np.zeros(steps, dtype=int)
    rewards = np.zeros(steps)
    optimal = np.zeros(steps, dtype=bool)
    regret = np.zeros(steps)
    cum = 0.0
    for t in range(steps):
        a = policy.select()
        means_before = bandit.means
        r = bandit.pull(a)
        policy.update(a, r)
        arms[t], rewards[t] = a, r
        optimal[t] = means_before[a] == means_before.max()
        cum += means_before.max() - means_before[a]
        regret[t] = cum
        if on_step is not None:
            on_step(t, a, r, policy.stats())
    return Result(arms, rewards, optimal, regret, getattr(policy, "name", type(policy).__name__))


def compare(bandit_factory: Callable[[int], Bandit], policy_factories: dict[str, Callable[[int], BanditPolicy]],
            steps: int = 1000, runs: int = 200) -> dict[str, dict[str, np.ndarray]]:
    """Average learning curves over ``runs`` random bandits (same bandits for every policy).

    Returns ``{name: {"avg_reward": (T,), "pct_optimal": (T,), "regret": (T,)}}``."""
    out = {}
    for name, make in policy_factories.items():
        acc = {"avg_reward": np.zeros(steps), "pct_optimal": np.zeros(steps), "regret": np.zeros(steps)}
        for i in range(runs):
            res = run(bandit_factory(i), make(i), steps)
            acc["avg_reward"] += res.rewards
            acc["pct_optimal"] += res.optimal
            acc["regret"] += res.regret
        out[name] = {k: v / runs for k, v in acc.items()}
    return out
