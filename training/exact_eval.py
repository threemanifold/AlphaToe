"""
Exact evaluation of a network against minimax on solved games (Connect2, Tic-Tac-Toe).

This is a *diagnostic*, not a training signal: training stays pure self-play so
the recipe carries over to games we cannot solve. For every reachable
non-terminal state we ask the raw network (no search):

* ``policy_acc``: is its argmax move one of the minimax-optimal moves?
* ``value_acc``: does round(value) match the minimax result (+1 / 0 / -1 for the mover)?
* ``value_mae``: mean |value - minimax value|.

Many states are only reachable through a blunder, so self-play never visits
them and the net has no data there; "all states" accuracy therefore has a
ceiling below 1. Pass ``visited`` (states seen in self-play so far) to also get
``policy_acc_visited`` / ``value_acc_visited`` over just those.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from games.base import Game, State


class Solution:
    """Minimax value (for the mover) and the set of optimal actions of every reachable state."""

    def __init__(self, game: Game):
        self.game = game

        @lru_cache(maxsize=None)
        def value(state: State) -> float:
            r = game.reward_for_mover(state)
            if r is not None:
                return r
            return max(-value(game.next_state(state, a)) for a in game.legal_actions(state))

        self.value = value
        self.states: list[State] = []
        seen = set()
        stack = [game.initial_state()]
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            if s.is_terminal:
                continue
            self.states.append(s)
            stack.extend(game.next_state(s, a) for a in game.legal_actions(s))
        self.states.sort(key=lambda s: (-len(game.legal_actions(s)), s.board))
        self.values = np.array([self.value(s) for s in self.states], dtype=np.float32)
        self.optimal = []
        for s, v in zip(self.states, self.values):
            self.optimal.append(np.array([a for a in game.legal_actions(s)
                                          if -self.value(game.next_state(s, a)) == v]))

    def __len__(self):
        return len(self.states)


def solve(game: Game) -> Solution:
    return Solution(game)


def exact_eval(game: Game, net, solution: Solution | None = None,
               visited: set[State] | None = None) -> dict[str, float]:
    sol = solution or solve(game)
    obs = np.stack([game.encode(s) for s in sol.states])
    masks = np.stack([game.legal_mask(s) for s in sol.states])
    priors, values = net.predict_batch(obs, masks)
    argmax = priors.argmax(-1)
    policy_hits = np.array([a in opt for a, opt in zip(argmax, sol.optimal)])
    value_hits = np.clip(np.round(values), -1, 1) == sol.values
    out = {
        "policy_acc": float(policy_hits.mean()),
        "value_acc": float(value_hits.mean()),
        "value_mae": float(np.abs(values - sol.values).mean()),
        "n_states": len(sol),
    }
    if visited is not None:
        sel = np.array([s in visited for s in sol.states])
        if sel.any():
            out.update({"policy_acc_visited": float(policy_hits[sel].mean()),
                        "value_acc_visited": float(value_hits[sel].mean()),
                        "n_visited": int(sel.sum())})
    return out
