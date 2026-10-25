"""Matplotlib view of an MCTS search tree.

``draw_tree(game, root, max_depth=3, top_k=4)`` draws the most-visited ``top_k``
children at each level down to ``max_depth``. Each box shows the move that led
there, its visit count N, the parent's Q for that move, and the prior P. Box
colour encodes Q from the root player's perspective (red bad, green good), so
you can read the principal variation as the greenest path on even plies and
the reddest on odd plies.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from agents.mcts import Node
from games import Game
from games.base import symbol


def _layout(node: Node, depth: int, max_depth: int, top_k: int, x0: float) -> tuple[list, float]:
    """Return (rows, width). rows: list of (depth, x, action, node, parent_x)."""
    if depth >= max_depth or not node.children:
        return [], 1.0
    kids = sorted(node.children.items(), key=lambda kv: -kv[1].visit_count)[:top_k]
    kids = [(a, c) for a, c in kids if c.visit_count > 0] or kids[:1]
    rows, x = [], x0
    centers = []
    for a, c in kids:
        sub, w = _layout(c, depth + 1, max_depth, top_k, x)
        cx = x + w / 2
        centers.append((a, c, cx, sub))
        rows.extend(sub)
        x += w
    width = x - x0
    out = []
    for a, c, cx, sub in centers:
        out.append((depth + 1, cx, a, c, None))
    return out + rows, width


def draw_tree(game: Game, root: Node, max_depth: int = 3, top_k: int = 4, ax=None, title: str | None = None):
    rows, width = _layout(root, 0, max_depth, top_k, 0.0)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 1.6 * width), 1.6 * (max_depth + 1)))
    ax.set_xlim(-0.2, width + 0.2)
    ax.set_ylim(max_depth + 0.7, -0.7)
    ax.axis("off")
    cmap = plt.get_cmap("RdYlGn")

    # positions: root at centre, children by layout; we need parent coords for edges
    pos = {id(root): (width / 2, 0)}
    # rows were built parent-first per subtree, so a parent is always placed before its children
    by_node = {}
    for depth, x, a, node, _ in rows:
        pos[id(node)] = (x, depth)
        by_node[id(node)] = (depth, x, a, node)

    def parent_of(target):
        stack = [root]
        while stack:
            n = stack.pop()
            for c in n.children.values():
                if c is target:
                    return n
                stack.append(c)
        return None

    mover = root.state.player
    rx, ry = pos[id(root)]
    ax.add_patch(FancyBboxPatch((rx - 0.45, ry - 0.28), 0.9, 0.56, boxstyle="round,pad=0.02", fc="#eeeeee", ec="k"))
    ax.text(rx, ry, f"root  {symbol(mover)} to move\nN={root.visit_count}  V={root.value():+.2f}",
            ha="center", va="center", fontsize=8)

    for depth, x, a, node in by_node.values():
        parent = parent_of(node)
        px, py = pos[id(parent)]
        ax.plot([px, x], [py + 0.28, depth - 0.28], color="#888", lw=0.8 + 3 * node.visit_count / max(root.visit_count, 1), zorder=1)
        q_parent = -node.value() if node.visit_count else 0.0            # Q for the player who chose `a`
        q_root = q_parent if depth % 2 == 1 else -q_parent                 # from the root player's view
        color = cmap(0.5 + 0.5 * q_root) if node.visit_count else "#dddddd"
        ax.add_patch(FancyBboxPatch((x - 0.45, depth - 0.28), 0.9, 0.56, boxstyle="round,pad=0.02",
                                    fc=color, ec="k", lw=0.6, alpha=0.9, zorder=2))
        who = symbol(parent.state.player)  # the player who made move `a`
        child_state = node.state if node.state is not None else game.next_state(parent.state, a)  # unvisited: no state yet
        tag = "T " if child_state.is_terminal else ""
        ax.text(x, depth, f"{tag}{who}:{game.action_to_str(a)}\nN={node.visit_count} Q={q_parent:+.2f}\nP={node.prior:.2f}",
                ha="center", va="center", fontsize=7, zorder=3)
    ax.set_title(title or f"MCTS tree, {root.visit_count} simulations (top {top_k} per node, depth {max_depth}); colour = Q for {symbol(mover)}",
                 fontsize=9)
    return ax
