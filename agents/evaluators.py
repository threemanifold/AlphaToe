"""
Leaf evaluators for MCTS.

``evaluate(game, state) -> (priors, value)``

* ``priors``: np.ndarray of shape (action_size,), zero on illegal moves, sums to 1.
* ``value``: float in [-1, 1], the estimated outcome **for the player to move** in ``state``.

Pure MCTS uses uniform priors and random rollouts. AlphaZero swaps in a neural
network that returns both. The search code never knows which one it has.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from games.base import Game, State


class Evaluator(Protocol):
    name: str

    def evaluate(self, game: Game, state: State) -> tuple[np.ndarray, float]: ...


def uniform_priors(game: Game, state: State) -> np.ndarray:
    mask = game.legal_mask(state)
    return mask / mask.sum()


class UniformEvaluator:
    """No knowledge at all: uniform priors, value 0. The tree does all the work."""

    name = "uniform"

    def evaluate(self, game, state):
        return uniform_priors(game, state), 0.0


class RolloutEvaluator:
    """Classic MCTS leaf evaluation: average the result of ``n_rollouts`` uniformly
    random playouts to the end of the game. More rollouts = less noisy value, but
    each one costs a full game, so this trades off directly against the number of
    simulations. Priors are uniform."""

    def __init__(self, n_rollouts: int = 1, seed: int | None = None):
        self.n_rollouts = n_rollouts
        self.rng = np.random.default_rng(seed)
        self.name = f"rollout(x{n_rollouts})"

    def evaluate(self, game, state):
        total = 0.0
        for _ in range(self.n_rollouts):
            outcome = game.random_playout(state, self.rng)
            total += outcome * state.player  # outcome is from X's view; convert to mover's view
        return uniform_priors(game, state), total / self.n_rollouts


class NetworkEvaluator:
    """AlphaZero leaf evaluation: one forward pass of a :class:`agents.network.PolicyValueNet`.

    Priors are the masked softmax of the policy head; the value is the value head,
    which is trained to be from the mover's perspective, so no conversion is needed."""

    def __init__(self, net, name: str = "net"):
        self.net = net
        self.name = name

    def evaluate(self, game, state):
        priors, value = self.net.predict(game.encode(state), game.legal_mask(state))
        return priors, value
