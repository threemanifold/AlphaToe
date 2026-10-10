"""Live / static learning curves for the training loop (matplotlib)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


class LearningCurves:
    def __init__(self, title: str, live: bool = False):
        self.live = live
        if live:
            plt.ion()
        self.fig, self.axes = plt.subplots(1, 3, figsize=(13, 3.8))
        self.fig.suptitle(title)
        self.fig.tight_layout(rect=(0, 0, 1, 0.94))
        if live:
            self.fig.show()

    def update(self, metrics: list[dict]) -> None:
        it = [m["iteration"] for m in metrics]
        ax_l, ax_a, ax_w = self.axes
        for ax in self.axes:
            ax.clear()
        ax_l.plot(it, [m["loss_policy"] for m in metrics], label="policy CE")
        ax_l.plot(it, [m["loss_value"] for m in metrics], label="value MSE")
        ax_l.set_title("training loss"); ax_l.set_xlabel("iteration"); ax_l.legend(); ax_l.grid(alpha=0.3)
        if "policy_acc" in metrics[-1]:
            ax_a.plot(it, [m["policy_acc"] for m in metrics], color="C0", label="policy optimal (all states)")
            ax_a.plot(it, [m["value_acc"] for m in metrics], color="C1", label="value correct (all states)")
            if "policy_acc_visited" in metrics[-1]:
                ax_a.plot(it, [m.get("policy_acc_visited", np.nan) for m in metrics], color="C0", ls="--", label="policy optimal (visited)")
                ax_a.plot(it, [m.get("value_acc_visited", np.nan) for m in metrics], color="C1", ls="--", label="value correct (visited)")
            ax_a.set_ylim(0, 1.02)
            ax_a.set_title("exact accuracy vs minimax (raw net, all states)")
            ax_a.legend(loc="lower right")
        else:
            ax_a.text(0.5, 0.5, "exact eval needs a solved game\n(connect2 / tictactoe)", ha="center", va="center",
                      transform=ax_a.transAxes, color="#777")
            ax_a.set_title("exact accuracy vs minimax")
        ax_a.set_xlabel("iteration"); ax_a.grid(alpha=0.3)
        ev = [m for m in metrics if "eval_score" in m]   # arena may run only every n iterations
        if ev:
            it_ev = [m["iteration"] for m in ev]
            ax_w.plot(it_ev, [m["eval_score"] for m in ev], marker="o",
                      label=f"score vs {ev[-1].get('eval_opponent', 'minimax')} (AZ agent)")
            ax_w.plot(it_ev, [m["eval_draw_rate"] for m in ev], marker=".", alpha=0.6, label="draw rate")
            ax_w.set_ylim(-1.02, 1.02)
            ax_w.legend(loc="lower right")
            ax_w.set_title(f"arena vs {ev[-1].get('eval_opponent', 'minimax')}")
        else:
            ax_w.plot(it, [m["selfplay_draw_rate"] for m in metrics], label="self-play draw rate")
            ax_w.plot(it, [m["selfplay_x_win_rate"] for m in metrics], label="self-play X win rate")
            ax_w.set_ylim(0, 1.02)
            ax_w.legend(loc="lower right")
            ax_w.set_title("self-play outcomes (no arena: use --eval-games)")
        ax_w.set_xlabel("iteration"); ax_w.grid(alpha=0.3)
        if self.live:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)

    def save(self, path) -> None:
        self.fig.savefig(path, dpi=130)

    def close(self) -> None:
        plt.close(self.fig)
