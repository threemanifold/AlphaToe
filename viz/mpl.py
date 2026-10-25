"""Matplotlib rendering: static figures for notebooks / saved images / GIFs.

``draw_state(game, state, ax, policy=..., value=..., last_action=...)`` draws
one position; ``draw_history(game, history)`` lays a whole game out as a strip.
Policies are drawn as a heat-map over empty cells with the probability printed
in each cell, which is the main tool for *seeing* what MCTS / the network thinks.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from games import Game
from games.base import State, symbol
from games.ultimate_tictactoe import FULL
from .geometry import geometry_for

X_COLOR, O_COLOR = "#d1495b", "#1f6fb2"
HEAT = plt.get_cmap("YlOrRd")


def _mark(ax, x, y, v, size, lw, alpha=1.0, zorder=3, disc=False):
    """Draw X or O (or a filled disc of X's / O's colour) centred at (x, y) with the given size (in data units)."""
    if disc and v in (1, -1):
        ax.add_patch(plt.Circle((x, y), size * 0.4, color=X_COLOR if v == 1 else O_COLOR, ec="k", lw=0.8,
                                alpha=alpha, zorder=zorder))
        return
    h = size * 0.32
    if v == 1:
        ax.plot([x - h, x + h], [y - h, y + h], color=X_COLOR, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
        ax.plot([x - h, x + h], [y + h, y - h], color=X_COLOR, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)
    elif v == -1:
        ax.add_patch(plt.Circle((x, y), h, fill=False, color=O_COLOR, lw=lw, alpha=alpha, zorder=zorder))


def draw_state(game: Game, state: State, ax=None, policy=None, value=None,
               last_action=None, title=None, show_action_labels=False):
    geo = geometry_for(game)
    if ax is None:
        _, ax = plt.subplots(figsize=(geo.cols * 0.8 + 0.4, geo.rows * 0.8 + 0.6))
    R, C = geo.rows, geo.cols
    ax.set_xlim(0, C)
    ax.set_ylim(R, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    # active-region highlight (ultimate) -- light tint
    for r, c in geo.highlight_cells(state):
        ax.add_patch(Rectangle((c, r), 1, 1, color="#fff3b0", zorder=0))

    # policy heat-map
    if policy is not None:
        policy = np.asarray(policy, dtype=float)
        pmax = policy.max() if policy.max() > 0 else 1.0
        for a in np.flatnonzero(policy > 1e-4):
            if geo.rc_of(int(a)) is None:   # pass has no cell
                continue
            r, c = geo.rc_of(int(a))
            # colour scales with absolute probability but is boosted for the best
            # move(s) so peaked and flat policies both read well; capped so the
            # printed number stays legible.
            t = 0.1 + 0.35 * policy[a] / pmax + 0.3 * policy[a]
            ax.add_patch(Rectangle((c, r), 1, 1, color=HEAT(min(t, 0.75)), zorder=1))
            fs = 9 if C <= 4 else 6
            ax.text(c + 0.5, r + 0.5, f"{policy[a]:.2f}", ha="center", va="center", fontsize=fs, zorder=3)

    # grid
    for i in range(C + 1):
        ax.plot([i, i], [0, R], color="k", lw=2.5 if (i in geo.thick_lines or i in (0, C)) else 0.8, zorder=2)
    for i in range(R + 1):
        ax.plot([0, C], [i, i], color="k", lw=2.5 if (i in geo.thick_lines or i in (0, R)) else 0.8, zorder=2)

    # stones
    lw = 3 if C <= 4 else 1.6
    for r in range(R):
        for c in range(C):
            v = geo.cell_value(state, r, c)
            if v:
                _mark(ax, c + 0.5, r + 0.5, v, 1.0, lw, disc=geo.stone == "disc")
            elif show_action_labels and not state.is_terminal:
                ax.text(c + 0.5, r + 0.5, game.action_to_str(geo.action_at(r, c)),
                        ha="center", va="center", fontsize=6, color="#999", zorder=3)

    # last move marker
    if last_action is not None and geo.rc_of(last_action) is not None:
        r, c = geo.rc_of(last_action)
        ax.add_patch(Rectangle((c + 0.05, r + 0.05), 0.9, 0.9, fill=False, color="#2a9d8f", lw=2, zorder=4))

    # macro marks (ultimate): big X/O over won boards, grey over full boards
    for r0, c0, size, v in geo.macro_marks(state):
        if v == FULL:
            ax.add_patch(Rectangle((c0, r0), size, size, color="#999", alpha=0.35, zorder=5))
        else:
            ax.add_patch(Rectangle((c0, r0), size, size, color="white", alpha=0.6, zorder=5))
            _mark(ax, c0 + size / 2, r0 + size / 2, v, size, 6, alpha=0.9, zorder=6)

    # title / status
    if title is None:
        if state.is_terminal:
            o = state.outcome
            title = "draw" if o == 0 else f"{symbol(o)} wins"
        else:
            title = f"{symbol(state.player)} to move"
        if value is not None:
            title += f"   v={value:+.2f}"
    ax.set_title(title, fontsize=10)
    return ax


def draw_history(game: Game, history, final_state=None, max_cols=6, show_policy=True):
    """Draw every position of a game (as returned by ``play_game``) in a grid."""
    frames = [(s, a, info) for s, a, info in history]
    if final_state is not None:
        frames.append((final_state, None, {}))
    n = len(frames)
    cols = min(n, max_cols)
    rows = int(np.ceil(n / cols))
    geo = geometry_for(game)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * (geo.cols * 0.45 + 0.6), rows * (geo.rows * 0.45 + 0.9)))
    axes = np.atleast_1d(axes).ravel()
    prev_action = None
    for ax, (s, a, info) in zip(axes, frames):
        draw_state(game, s, ax=ax, policy=info.get("policy") if show_policy else None,
                   value=info.get("value"), last_action=prev_action)
        prev_action = a
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig
