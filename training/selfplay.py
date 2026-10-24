"""
One self-play game: the newest network + MCTS plays both sides.

* Dirichlet noise is mixed into the root priors every move (exploration of
  moves the net underrates).
* The first ``temperature_moves`` plies are sampled from the visit distribution
  (T = 1) for game diversity; after that the most-visited move is played.
* The training target for each position is the raw visit distribution,
  regardless of how the move was picked. The value target is filled in at the
  end of the game: ``z = outcome * state.player``.
"""
from __future__ import annotations

import numpy as np

from agents.evaluators import NetworkEvaluator
from agents.mcts import MCTS, Node
from games.base import Game
from .buffer import Sample


def play_selfplay_game(game: Game, net, n_simulations: int = 100, c: float = 1.4,
                       dirichlet_alpha: float | None = None, dirichlet_eps: float = 0.25,
                       temperature_moves: int = 2, seed: int | None = None):
    """Returns (samples, outcome, history) where history is [(state, action, info)]."""
    if dirichlet_alpha is None:
        dirichlet_alpha = 10.0 / game.action_size  # AlphaZero's rule of thumb (0.03 for Go's 361 moves)
    search = MCTS(game, NetworkEvaluator(net), rule="puct", c=c,
                  dirichlet_alpha=dirichlet_alpha, dirichlet_eps=dirichlet_eps, seed=seed)
    state = game.initial_state()
    root = Node(state, 1.0)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    history = []
    ply = 0
    while not state.is_terminal:
        search.run(root, n_simulations)
        info = search.root_info(root)
        records.append((game.encode(state), info["policy"], game.legal_mask(state), state.player))
        action = search.choose(root, temperature=1.0 if ply < temperature_moves else 0.0)
        history.append((state, action, info))
        root = search.child(root, action)  # reuse the subtree
        state = root.state
        ply += 1
    outcome = state.outcome
    samples = [Sample(obs, pol, mask, float(outcome * player)) for obs, pol, mask, player in records]
    return samples, outcome, history
