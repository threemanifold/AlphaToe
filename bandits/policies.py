"""
Bandit policies. All share:

    policy.reset(k)              start fresh with k arms
    arm = policy.select()        choose an arm
    policy.update(arm, reward)   learn
    policy.stats() -> dict       what the visualizers draw:
        "estimates": per-arm value estimate (np.ndarray k)
        "counts":    per-arm pull counts
        "upper":     optional per-arm upper confidence bound / exploration bonus edge
        "probs":     optional per-arm selection probability (Thompson / Gradient / eps-greedy)
        "samples":   optional per-arm sample drawn at the last select() (Thompson)
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class BanditPolicy(Protocol):
    name: str

    def reset(self, k: int) -> None: ...
    def select(self) -> int: ...
    def update(self, arm: int, reward: float) -> None: ...
    def stats(self) -> dict: ...


class _Base:
    name = "base"

    def __init__(self, seed: int | None = None, step_size: float | None = None, init: float = 0.0):
        """``step_size=None`` -> sample averages; a constant (e.g. 0.1) tracks non-stationary arms.
        ``init`` sets optimistic initial values."""
        self.rng = np.random.default_rng(seed)
        self.step_size = step_size
        self.init = init
        self.reset(1)

    def reset(self, k: int) -> None:
        self.k = k
        self.q = np.full(k, float(self.init))
        self.n = np.zeros(k, dtype=int)
        self.t = 0

    def update(self, arm: int, reward: float) -> None:
        self.n[arm] += 1
        self.t += 1
        alpha = self.step_size if self.step_size is not None else 1.0 / self.n[arm]
        self.q[arm] += alpha * (reward - self.q[arm])

    def _argmax_random_ties(self, x: np.ndarray) -> int:
        best = np.flatnonzero(x == x.max())
        return int(self.rng.choice(best))

    def stats(self) -> dict:
        return {"estimates": self.q.copy(), "counts": self.n.copy()}

    def __repr__(self):
        return self.name


class RandomPolicy(_Base):
    name = "random"

    def select(self) -> int:
        return int(self.rng.integers(self.k))

    def stats(self):
        return {**super().stats(), "probs": np.full(self.k, 1.0 / self.k)}


class Greedy(_Base):
    """Pure exploitation. Combine with ``init`` > max reward for 'optimistic initial values'."""

    name = "greedy"

    def select(self) -> int:
        return self._argmax_random_ties(self.q)


class EpsilonGreedy(_Base):
    name = "eps-greedy"

    def __init__(self, epsilon: float = 0.1, **kw):
        self.epsilon = epsilon
        super().__init__(**kw)
        self.name = f"eps-greedy({epsilon})"

    def select(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.k))
        return self._argmax_random_ties(self.q)

    def stats(self):
        probs = np.full(self.k, self.epsilon / self.k)
        probs[np.flatnonzero(self.q == self.q.max())] += (1 - self.epsilon) / (self.q == self.q.max()).sum()
        return {**super().stats(), "probs": probs}


class UCB1(_Base):
    """Upper Confidence Bound: argmax q + c * sqrt(ln t / n). Untried arms first.

    This is exactly the UCT selection rule in MCTS with the node's children as arms.
    """

    name = "ucb1"

    def __init__(self, c: float = math.sqrt(2), **kw):
        self.c = c
        super().__init__(**kw)
        self.name = f"ucb1(c={c:.2g})"

    def bonus(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            b = self.c * np.sqrt(np.log(max(self.t, 1)) / np.maximum(self.n, 1))
        b[self.n == 0] = np.inf
        return b

    def select(self) -> int:
        return self._argmax_random_ties(self.q + self.bonus())

    def stats(self):
        return {**super().stats(), "upper": self.q + self.bonus()}


class ThompsonSampling(_Base):
    """Bayesian posterior sampling.

    * Bernoulli arms: Beta(alpha, beta) posterior per arm.
    * Gaussian arms (known noise std ``obs_std``): Normal posterior with prior N(prior_mean, prior_std^2).
    """

    name = "thompson"

    def __init__(self, kind: str = "gaussian", obs_std: float = 1.0, prior_mean: float = 0.0,
                 prior_std: float = 1.0, **kw):
        self.kind, self.obs_std, self.prior_mean, self.prior_std = kind, obs_std, prior_mean, prior_std
        super().__init__(**kw)
        self.name = f"thompson({kind})"

    def reset(self, k):
        super().reset(k)
        self.alpha = np.ones(k)
        self.beta = np.ones(k)
        self.sum_r = np.zeros(k)
        self.last_samples = np.zeros(k)

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        """(mean, std) of the posterior per arm (Gaussian case)."""
        prec = 1 / self.prior_std**2 + self.n / self.obs_std**2
        mean = (self.prior_mean / self.prior_std**2 + self.sum_r / self.obs_std**2) / prec
        return mean, 1 / np.sqrt(prec)

    def select(self) -> int:
        if self.kind == "bernoulli":
            self.last_samples = self.rng.beta(self.alpha, self.beta)
        else:
            m, s = self._posterior()
            self.last_samples = self.rng.normal(m, s)
        return int(np.argmax(self.last_samples))

    def update(self, arm, reward):
        super().update(arm, reward)
        self.sum_r[arm] += reward
        if self.kind == "bernoulli":
            self.alpha[arm] += reward
            self.beta[arm] += 1 - reward

    def stats(self):
        if self.kind == "bernoulli":
            mean = self.alpha / (self.alpha + self.beta)
            var = self.alpha * self.beta / ((self.alpha + self.beta) ** 2 * (self.alpha + self.beta + 1))
            std = np.sqrt(var)
        else:
            mean, std = self._posterior()
        # selection probability by Monte Carlo (cheap, k small)
        if self.kind == "bernoulli":
            draws = self.rng.beta(self.alpha, self.beta, size=(400, self.k))
        else:
            draws = self.rng.normal(mean, std, size=(400, self.k))
        probs = np.bincount(draws.argmax(1), minlength=self.k) / 400
        return {"estimates": mean, "counts": self.n.copy(), "upper": mean + 2 * std,
                "lower": mean - 2 * std, "probs": probs, "samples": self.last_samples.copy()}


class Gradient(_Base):
    """Gradient bandit (softmax over preferences) with reward baseline. Sutton & Barto 2.8."""

    name = "gradient"

    def __init__(self, alpha: float = 0.1, baseline: bool = True, **kw):
        self.alpha, self.baseline = alpha, baseline
        super().__init__(**kw)
        self.name = f"gradient(a={alpha})"

    def reset(self, k):
        super().reset(k)
        self.h = np.zeros(k)
        self.avg_reward = 0.0

    def probs(self) -> np.ndarray:
        e = np.exp(self.h - self.h.max())
        return e / e.sum()

    def select(self) -> int:
        return int(self.rng.choice(self.k, p=self.probs()))

    def update(self, arm, reward):
        super().update(arm, reward)
        if self.baseline:
            self.avg_reward += (reward - self.avg_reward) / self.t
        p = self.probs()
        base = self.avg_reward if self.baseline else 0.0
        self.h -= self.alpha * (reward - base) * p
        self.h[arm] += self.alpha * (reward - base)

    def stats(self):
        return {**super().stats(), "probs": self.probs()}


POLICIES = {
    "random": RandomPolicy,
    "greedy": Greedy,
    "optimistic": lambda **kw: Greedy(init=kw.pop("init", 5.0), step_size=kw.pop("step_size", 0.1), **kw),
    "eps": EpsilonGreedy,
    "ucb": UCB1,
    "thompson": ThompsonSampling,
    "gradient": Gradient,
}


def make_policy(name: str, seed: int | None = None, **kw):
    return POLICIES[name](seed=seed, **kw)
