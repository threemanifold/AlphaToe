"""
Learning curves for a training run, live (during training) or from ``metrics.json``.

    uv run python -m training.plot checkpoints/uttt_4            # re-plot a finished run -> curves.png
    uv run python -m training.plot checkpoints/uttt_4 --show

Panels (only those the metrics support):
  policy CE with the entropy of the search targets (CE = H + KL, the gap is the fit),
  value MSE, total loss (CE + MSE, equal weights), self-play outcomes, game length,
  arena score with binomial error bars, exact accuracy vs minimax (solved games only).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _series(metrics, key):
    pts = [(m["iteration"], m[key]) for m in metrics if key in m and m[key] is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


class LearningCurves:
    def __init__(self, title: str, live: bool = False):
        self.live = live
        self.title = title
        self.fig = None
        if live:
            plt.ion()

    # ----------------------------------------------------------------- panels
    def _panels(self, metrics):
        last = metrics[-1]
        panels = [self._policy, self._value, self._total, self._outcomes]
        if any("game_length" in m for m in metrics):
            panels.append(self._length)
        if any("eval_score" in m for m in metrics):
            panels.append(self._arena)
        if "policy_acc" in last:
            panels.append(self._exact)
        return panels

    def _heldout(self, ax, metrics, key, color):
        if any(key in m for m in metrics):
            ax.plot(*_series(metrics, key), color=color, ls=":", lw=1.8, label="held-out (fresh games, before training)")

    def _policy(self, ax, metrics):
        ax.plot(*_series(metrics, "loss_policy"), color="C0", label="policy cross-entropy (buffer)")
        self._heldout(ax, metrics, "heldout_loss_policy", "C0")
        if any("target_entropy" in m for m in metrics):
            ax.plot(*_series(metrics, "target_entropy"), color="C0", ls="--", alpha=0.7,
                    label="entropy of search targets (floor)")
        ax.set_title("policy loss"); ax.legend(fontsize=8)

    def _value(self, ax, metrics):
        ax.plot(*_series(metrics, "loss_value"), color="C1", label="value MSE (buffer)")
        self._heldout(ax, metrics, "heldout_loss_value", "C1")
        ax.set_title("value loss (MSE vs outcome)"); ax.legend(fontsize=8)

    def _total(self, ax, metrics):
        ax.plot(*_series(metrics, "loss"), color="C3", label="total (buffer)")
        self._heldout(ax, metrics, "heldout_loss", "C3")
        ax.set_title("total loss = policy CE + value MSE"); ax.legend(fontsize=8)

    def _outcomes(self, ax, metrics):
        ax.plot(*_series(metrics, "selfplay_draw_rate"), color="C2", label="draw rate")
        ax.plot(*_series(metrics, "selfplay_x_win_rate"), color="C4", label="X win rate")
        ax.set_ylim(0, 1.02); ax.set_title("self-play outcomes"); ax.legend(fontsize=8)

    def _length(self, ax, metrics):
        ax.plot(*_series(metrics, "game_length"), color="C5")
        ax.set_title("mean self-play game length (plies)")

    def _arena(self, ax, metrics):
        ev = [m for m in metrics if "eval_score" in m]
        it = [m["iteration"] for m in ev]
        score = np.array([m["eval_score"] for m in ev])
        n = np.array([m.get("eval_games", 1) for m in ev])
        # score = mean of outcomes in {-1,0,1}; approximate SE from the win/loss split
        draws = np.array([m["eval_draw_rate"] for m in ev])
        var = np.clip((1 - draws) - score ** 2, 0, None)   # E[o^2] - E[o]^2 with E[o^2] = 1 - draw rate
        ax.errorbar(it, score, yerr=np.sqrt(var / n), color="C0", marker="o", ms=4, capsize=2, lw=1,
                    label=f"score vs {ev[-1].get('eval_opponent', 'minimax')}")
        ax.plot(it, draws, color="C1", marker=".", alpha=0.6, label="draw rate")
        ax.axhline(0, color="#999", lw=0.8, ls="--")
        ax.set_ylim(-1.05, 1.05); ax.set_title(f"arena vs {ev[-1].get('eval_opponent', 'minimax')} (AZ agent)")
        ax.legend(fontsize=8, loc="lower right")

    def _exact(self, ax, metrics):
        ax.plot(*_series(metrics, "policy_acc"), color="C0", label="policy optimal (all states)")
        ax.plot(*_series(metrics, "value_acc"), color="C1", label="value correct (all states)")
        if any("policy_acc_visited" in m for m in metrics):
            ax.plot(*_series(metrics, "policy_acc_visited"), color="C0", ls="--", label="policy optimal (visited)")
            ax.plot(*_series(metrics, "value_acc_visited"), color="C1", ls="--", label="value correct (visited)")
        ax.set_ylim(0, 1.02); ax.set_title("exact accuracy vs minimax (raw net)"); ax.legend(fontsize=8, loc="lower right")

    # ----------------------------------------------------------------- drawing
    def update(self, metrics: list[dict]) -> None:
        panels = self._panels(metrics)
        ncols = 3 if len(panels) > 4 else 2
        nrows = math.ceil(len(panels) / ncols)
        if self.fig is None or self.fig.axes and len(self.fig.axes) != nrows * ncols:
            if self.fig is not None:
                plt.close(self.fig)
            self.fig, _ = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows))
            self.fig.suptitle(self.title)
            if self.live:
                self.fig.show()
        axes = np.array(self.fig.axes).ravel()
        for ax in axes:
            ax.clear(); ax.set_visible(False)
        for ax, panel in zip(axes, panels):
            ax.set_visible(True)
            panel(ax, metrics)
            ax.set_xlabel("iteration"); ax.grid(alpha=0.3)
        self.fig.tight_layout(rect=(0, 0, 1, 0.95))
        if self.live:
            self.fig.canvas.draw_idle(); self.fig.canvas.flush_events(); plt.pause(0.001)

    def save(self, path) -> None:
        self.fig.savefig(path, dpi=130)

    def close(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)


def plot_run(run_dir: str | Path, show: bool = False) -> Path:
    """Re-plot a finished run from its metrics.json / config.json; writes curves.png."""
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    for m in metrics:  # older runs did not record the game length; it is n_samples / games
        m.setdefault("game_length", m["n_samples"] / cfg["games_per_iter"])
    arch = (f"conv {cfg['n_layers']}x{cfg['channels']}ch" if cfg.get("arch", "mlp") == "conv"
            else f"MLP {cfg['n_layers']}x{cfg['hidden']}")
    title = (f"AlphaZero on {cfg['game']}: {cfg['games_per_iter']} games x {cfg['n_simulations']} sims / iteration, "
             f"{arch}  ({run_dir.name})")
    curves = LearningCurves(title, live=False)
    curves.update(metrics)
    out = run_dir / "curves.png"
    curves.save(out)
    if show:
        plt.show()
    curves.close()
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="checkpoints/<run> directory with metrics.json and config.json")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    print("saved", plot_run(a.run_dir, show=a.show))
