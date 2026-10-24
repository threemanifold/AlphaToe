"""
Monte Carlo Tree Search with pluggable leaf evaluation (AlphaZero-shaped).

Conventions
-----------
* ``Node.value()`` is the mean backed-up value **for the player to move at that
  node**. So when a parent compares children it uses ``-child.value()``: a
  position that is great for my opponent is bad for me. Same negamax convention
  as ``MinimaxAgent`` and ``Game.reward_for_mover``.
* Selection rule ``"puct"`` (AlphaZero): ``Q + c * P * sqrt(N_parent) / (1 + N_child)``.
  Selection rule ``"uct"`` (classic UCB1): ``Q + c * sqrt(ln N_parent / N_child)``, untried first.
  With uniform priors PUCT behaves like a slightly less aggressive UCT.
* Terminal nodes return the exact game result and are never expanded.
* The policy returned to the caller is the root visit distribution; the move is
  its argmax (temperature 0) or a sample from ``N^(1/T)``.
* The search is written as a coroutine (``MCTS.search``): it yields the leaf state whenever
  it needs ``(priors, value)`` and resumes when they are sent back. ``MCTS.run`` drives it
  with the local evaluator (the classic blocking search). An actor that owns many games
  drives many searches at once and answers the yields in batches; the evaluation order
  and the rng draws within one search are identical either way.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Generator

import numpy as np

from games.base import Game, State
from .evaluators import Evaluator, RolloutEvaluator


class Node:
    """A tree node. ``state`` is ``None`` for a child that has never been selected: expansion
    records every legal move's prior but builds a child's state only when the search first
    descends into it (:meth:`MCTS.child`), which is about one child in eight on Ultimate."""
    __slots__ = ("state", "prior", "visit_count", "value_sum", "children")

    def __init__(self, state: State | None, prior: float):
        self.state = state
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: dict[int, Node] = {}

    @property
    def expanded(self) -> bool:
        return bool(self.children)

    @property
    def is_terminal(self) -> bool:
        return self.state.is_terminal

    def value(self) -> float:
        """Mean value for the player to move at this node (0 if unvisited)."""
        return self.value_sum / self.visit_count if self.visit_count else 0.0

    def __repr__(self):
        return f"Node(N={self.visit_count}, V={self.value():+.3f}, P={self.prior:.2f}, children={len(self.children)})"


def drive(search: Generator[State, tuple[np.ndarray, float], Node],
          evaluate: Callable[[State], tuple[np.ndarray, float]]) -> Node:
    """Run a search coroutine to completion, answering every request on the spot."""
    try:
        request = next(search)
        while True:
            request = search.send(evaluate(request))
    except StopIteration as done:
        return done.value


class MCTS:
    def __init__(self, game: Game, evaluator: Evaluator | None = None, rule: str = "puct", c: float = 1.4,
                 dirichlet_alpha: float | None = None, dirichlet_eps: float = 0.25,
                 seed: int | None = None):
        if rule not in ("puct", "uct"):
            raise ValueError("rule must be 'puct' or 'uct'")
        self.game = game
        self.evaluator = evaluator or RolloutEvaluator(seed=seed)
        self.rule = rule
        self.c = c
        self.dirichlet_alpha = dirichlet_alpha  # None = no root noise (play); e.g. 0.3 for self-play
        self.dirichlet_eps = dirichlet_eps
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ the 4 phases
    def search(self, root: Node, n_simulations: int,
               on_progress: Callable[[dict[str, Any], int], None] | None = None,
               progress_every: int = 10) -> Generator[State, tuple[np.ndarray, float], Node]:
        """The search as a coroutine. Yields a leaf ``State`` each time it needs
        ``(priors, value)`` for it; the caller sends them back and the search continues.
        Terminal leaves never yield. Returns ``root`` when ``n_simulations`` are done."""
        if not root.expanded and not root.is_terminal:
            priors, _ = yield root.state  # value of the root itself is irrelevant; children matter
            self._expand(root, priors)
        if self.dirichlet_alpha is not None:
            self._add_root_noise(root)
        for i in range(1, n_simulations + 1):
            yield from self._simulate(root)
            if on_progress is not None and (i % progress_every == 0 or i == n_simulations):
                on_progress(self.root_info(root, i), i)
        return root

    def run(self, root: Node, n_simulations: int,
            on_progress: Callable[[dict[str, Any], int], None] | None = None,
            progress_every: int = 10) -> Node:
        """Grow ``root`` by ``n_simulations`` simulations with the local evaluator and return it."""
        return drive(self.search(root, n_simulations, on_progress, progress_every),
                     lambda state: self.evaluator.evaluate(self.game, state))

    def _simulate(self, root: Node) -> Generator[State, tuple[np.ndarray, float], None]:
        node, path = root, [root]
        # 1. select: descend while the node has children
        while node.expanded:
            node = self.child(node, self._select_action(node))
            path.append(node)
        # 2./3. expand + evaluate the leaf (or read off the terminal result)
        if node.is_terminal:
            value = self.game.reward_for_mover(node.state)
        else:
            priors, value = yield node.state
            self._expand(node, priors)
        # 4. backup, flipping sign each ply (value is for the player to move at `node`)
        value = float(value)
        for n in reversed(path):
            n.visit_count += 1
            n.value_sum += value
            value = -value

    def _expand(self, node: Node, priors: np.ndarray) -> None:
        """One child per legal move, in ``legal_actions`` order (noise, ``choose`` and ``root_info``
        rely on that order); the children's states are built lazily by :meth:`child`."""
        for a in self.game.legal_actions(node.state):
            node.children[a] = Node(None, float(priors[a]))

    def child(self, node: Node, action: int) -> Node:
        """``node``'s child for ``action``, with its state built on first use."""
        c = node.children[action]
        if c.state is None:
            c.state = self.game.next_state(node.state, action)
        return c

    def _select_action(self, node: Node) -> int:
        best, best_score = -1, -math.inf
        sqrt_n = math.sqrt(node.visit_count)
        log_n = math.log(node.visit_count) if node.visit_count > 0 else 0.0
        for a, child in node.children.items():
            q = -child.value()  # child's value is for the opponent
            if self.rule == "puct":
                score = q + self.c * child.prior * sqrt_n / (1 + child.visit_count)
            else:
                score = math.inf if child.visit_count == 0 else q + self.c * math.sqrt(log_n / child.visit_count)
            if score > best_score:
                best, best_score = a, score
        return best

    def _add_root_noise(self, root: Node) -> None:
        actions = list(root.children)
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(actions))
        for a, n in zip(actions, noise):
            c = root.children[a]
            c.prior = (1 - self.dirichlet_eps) * c.prior + self.dirichlet_eps * n

    # ------------------------------------------------------------- read-outs
    def root_info(self, root: Node, simulations: int | None = None) -> dict[str, Any]:
        """Everything the visualizers want, as plain arrays over the action space."""
        A = self.game.action_size
        visits = np.zeros(A)
        q = np.full(A, np.nan)
        priors = np.zeros(A)
        for a, c in root.children.items():
            visits[a] = c.visit_count
            priors[a] = c.prior
            if c.visit_count:
                q[a] = -c.value()
        policy = visits / visits.sum() if visits.sum() else priors
        return {"policy": policy, "visits": visits, "q": q, "priors": priors,
                "value": float(root.value()), "simulations": simulations or root.visit_count,
                "rule": self.rule, "evaluator": getattr(self.evaluator, "name", "?")}

    def choose(self, root: Node, temperature: float = 0.0) -> int:
        actions = np.array(list(root.children))
        visits = np.array([root.children[a].visit_count for a in actions], dtype=float)
        if temperature == 0:
            best = actions[visits == visits.max()]
            return int(self.rng.choice(best))
        p = visits ** (1 / temperature)
        return int(self.rng.choice(actions, p=p / p.sum()))


class MCTSAgent:
    """Agent wrapper: runs ``n_simulations`` per move, reuses the subtree between moves.

    ``on_progress(info, i)`` (optional attribute) is called during the search so a UI
    can animate the visit counts while the agent thinks."""

    def __init__(self, n_simulations: int = 200, evaluator: Evaluator | None = None, rule: str = "puct",
                 c: float = 1.4, temperature: float = 0.0, n_rollouts: int = 1,
                 dirichlet_alpha: float | None = None, reuse_tree: bool = True, seed: int | None = None):
        self.n_simulations = n_simulations
        self.temperature = temperature
        self.reuse_tree = reuse_tree
        self.seed = seed
        self._evaluator = evaluator or RolloutEvaluator(n_rollouts=n_rollouts, seed=seed)
        self._kw = dict(rule=rule, c=c, dirichlet_alpha=dirichlet_alpha, seed=seed)
        self.name = f"mcts({n_simulations} sims, {rule}, {self._evaluator.name})"
        self.on_progress: Callable[[dict[str, Any], int], None] | None = None
        self.search: MCTS | None = None
        self.root: Node | None = None
        self.last_root: Node | None = None  # root of the most recent search, for tree plots

    def reset(self):
        self.root = None

    def _find_root(self, state: State) -> Node:
        """Reuse the subtree if the game continued from our last search."""
        if self.reuse_tree and self.root is not None:
            if self.root.state == state:
                return self.root
            for child in self.root.children.values():          # opponent's reply
                if child.state == state:                       # (a never-visited child has no state
                    return child                               #  and no subtree: nothing to reuse)
                for grandchild in child.children.values():    # ...after our planned move
                    if grandchild.state == state:
                        return grandchild
        return Node(state, 1.0)

    def act(self, game: Game, state: State):
        if self.search is None or self.search.game is not game:
            self.search = MCTS(game, self._evaluator, **self._kw)
            self.root = None
        root = self._find_root(state)
        self.search.run(root, self.n_simulations, on_progress=self.on_progress)
        action = self.search.choose(root, self.temperature)
        info = self.search.root_info(root)
        info["reused_visits"] = int(root.visit_count - self.n_simulations)
        self.last_root = root
        self.root = self.search.child(root, action) if self.reuse_tree else None
        return action, info
