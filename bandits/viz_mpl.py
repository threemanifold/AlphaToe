"""Matplotlib views for bandits: learning-curve comparison and per-arm state."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .env import Bandit


def plot_comparison(curves: dict[str, dict[str, np.ndarray]], title: str | None = None):
    """``curves`` as returned by :func:`bandits.run.compare`."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for name, c in curves.items():
        axes[0].plot(c["avg_reward"], label=name, lw=1.2)
        axes[1].plot(100 * c["pct_optimal"], label=name, lw=1.2)
        axes[2].plot(c["regret"], label=name, lw=1.2)
    axes[0].set(title="average reward per step", xlabel="step")
    axes[1].set(title="% optimal action", xlabel="step", ylim=(0, 100))
    axes[2].set(title="cumulative regret", xlabel="step")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=8, loc="upper left")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_arms(bandit: Bandit, stats: dict, ax=None, show_truth: bool = True, title: str | None = None):
    """Per-arm view: true mean, estimate, confidence/bonus whisker, pull counts, selection probs."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.1 * bandit.k + 1, 4))
    k = bandit.k
    x = np.arange(k)
    est = stats["estimates"]
    counts = stats["counts"]
    lo, hi = bandit.reward_range()
    if "upper" in stats:
        up = np.where(np.isfinite(stats["upper"]), stats["upper"], hi)
        low = stats.get("lower", est)
        ax.vlines(x, low, up, color="#e9a23b", lw=6, alpha=0.6, label="bound / bonus")
    ax.scatter(x, est, color="#1f6fb2", zorder=3, s=60, label="estimate")
    if show_truth:
        ax.scatter(x, bandit.means, marker="_", color="k", s=400, lw=2, zorder=4, label="true mean")
        ax.scatter([bandit.optimal_arm], [bandit.means[bandit.optimal_arm]], marker="*", color="k", s=160, zorder=5)
    for i in range(k):
        ax.text(i, lo + 0.02 * (hi - lo), f"n={counts[i]}", ha="center", va="bottom", fontsize=8, color="#555")
    if "probs" in stats:
        p = stats["probs"]
        ax.bar(x, p * 0.25 * (hi - lo), bottom=lo, width=0.6, color="#2a9d8f", alpha=0.35, label="P(select)")
    ax.set_xticks(x)
    ax.set_xlabel("arm")
    ax.set_ylabel("reward")
    ax.set_ylim(lo, hi)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    if title:
        ax.set_title(title)
    return ax
