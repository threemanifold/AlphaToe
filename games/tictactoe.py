"""Classic 3x3 Tic-Tac-Toe. Actions are cell indices 0..8, row-major."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import Game, State, symbol

LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6),             # diagonals
)


def winner_3x3(cells) -> int:
    """Return 1 / -1 if that player has three in a row on a 9-cell board, else 0."""
    for a, b, c in LINES:
        v = cells[a]
        if v != 0 and v == cells[b] == cells[c]:
            return v
    return 0


# The 8 symmetries of the square as permutations of cell indices
# (new_cells[i] = old_cells[perm[i]]).
def _perm(f):
    out = []
    for i in range(9):
        r, c = divmod(i, 3)
        rr, cc = f(r, c)
        out.append(rr * 3 + cc)
    return np.array(out)


SYMMETRY_PERMS: list[np.ndarray] = [
    _perm(lambda r, c: (r, c)),
    _perm(lambda r, c: (c, 2 - r)),       # rot90
    _perm(lambda r, c: (2 - r, 2 - c)),   # rot180
    _perm(lambda r, c: (2 - c, r)),       # rot270
    _perm(lambda r, c: (r, 2 - c)),       # flip horizontal
    _perm(lambda r, c: (2 - r, c)),       # flip vertical
    _perm(lambda r, c: (c, r)),           # transpose
    _perm(lambda r, c: (2 - c, 2 - r)),   # anti-transpose
]


@dataclass(frozen=True, slots=True)
class TicTacToeState(State):
    board: tuple[int, ...]  # 9 cells, row-major

    @property
    def winner(self) -> int:
        return winner_3x3(self.board)

    @property
    def is_terminal(self) -> bool:
        return self.winner != 0 or 0 not in self.board

    @property
    def outcome(self) -> Optional[int]:
        w = self.winner
        if w:
            return w
        return 0 if 0 not in self.board else None


class TicTacToe(Game):
    name = "tictactoe"
    action_size = 9
    observation_shape = (2, 3, 3)

    def initial_state(self) -> TicTacToeState:
        return TicTacToeState(player=1, board=(0,) * 9)

    def legal_actions(self, state: TicTacToeState) -> list[int]:
        if state.is_terminal:
            return []
        return [i for i, v in enumerate(state.board) if v == 0]

    def next_state(self, state: TicTacToeState, action: int) -> TicTacToeState:
        if state.board[action] != 0 or state.is_terminal:
            raise ValueError(f"illegal action {action} in\n{self.to_ascii(state)}")
        b = list(state.board)
        b[action] = state.player
        return TicTacToeState(player=-state.player, board=tuple(b))

    def encode(self, state: TicTacToeState) -> np.ndarray:
        b = np.asarray(state.board, dtype=np.float32).reshape(3, 3) * state.player
        return np.stack([(b == 1), (b == -1)]).astype(np.float32)

    def symmetries(self, obs, policy):
        out = []
        flat = obs.reshape(obs.shape[0], 9)
        for p in SYMMETRY_PERMS:
            out.append((flat[:, p].reshape(obs.shape).copy(), policy[p].copy()))
        return out

    def to_ascii(self, state: TicTacToeState) -> str:
        rows = [" ".join(symbol(state.board[r * 3 + c]) for c in range(3)) for r in range(3)]
        return "\n".join(rows) + f"\nto move: {symbol(state.player)}"

    def action_to_str(self, action: int) -> str:
        r, c = divmod(action, 3)
        return f"{'abc'[c]}{r + 1}"

    def parse_action(self, text: str) -> int:
        t = text.strip().lower()
        if t.isdigit():
            return int(t)
        c, r = "abc".index(t[0]), int(t[1]) - 1
        return r * 3 + c
