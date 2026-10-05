"""
Connect2 -- the toy game from https://joshvarty.github.io/AlphaZero/

A 1x4 board. Players alternate placing a stone on an empty cell; the first to
get two of their own stones side by side wins. Full board without a pair = draw.
The whole game tree has 53 reachable states (24 terminal: 12 wins / 8 losses /
4 draws from player +1's view), so it is small enough to inspect by hand, which
makes it the ideal first target for debugging MCTS and AlphaZero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import Game, State, symbol


def _winner(board: tuple[int, ...]) -> int:
    for a, b in zip(board, board[1:]):
        if a != 0 and a == b:
            return a
    return 0


@dataclass(frozen=True, slots=True)
class Connect2State(State):
    board: tuple[int, ...]  # length 4, values in {1, 0, -1}

    @property
    def winner(self) -> int:
        return _winner(self.board)

    @property
    def is_terminal(self) -> bool:
        return self.winner != 0 or 0 not in self.board

    @property
    def outcome(self) -> Optional[int]:
        w = self.winner
        if w:
            return w
        return 0 if 0 not in self.board else None


class Connect2(Game):
    name = "connect2"
    size = 4
    action_size = 4
    observation_shape = (2, 4)

    def initial_state(self) -> Connect2State:
        return Connect2State(player=1, board=(0,) * self.size)

    def legal_actions(self, state: Connect2State) -> list[int]:
        if state.is_terminal:
            return []
        return [i for i, v in enumerate(state.board) if v == 0]

    def next_state(self, state: Connect2State, action: int) -> Connect2State:
        if state.board[action] != 0 or state.is_terminal:
            raise ValueError(f"illegal action {action} in\n{self.to_ascii(state)}")
        b = list(state.board)
        b[action] = state.player
        return Connect2State(player=-state.player, board=tuple(b))

    def encode(self, state: Connect2State) -> np.ndarray:
        b = np.asarray(state.board, dtype=np.float32) * state.player
        return np.stack([(b == 1), (b == -1)]).astype(np.float32)

    def symmetries(self, obs, policy):
        return [(obs, policy), (obs[:, ::-1].copy(), policy[::-1].copy())]

    def to_ascii(self, state: Connect2State) -> str:
        row = " ".join(symbol(v) for v in state.board)
        return f"[{row}]  to move: {symbol(state.player)}"
