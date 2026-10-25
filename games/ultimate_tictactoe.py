"""
Ultimate ("recursive") Tic-Tac-Toe.

Nine 3x3 local boards arranged in a 3x3 macro board. A move in local board B at
cell C sends the opponent to local board C. If that board is already decided
(won or full) the opponent may play in any undecided board. Winning a local
board claims that macro cell; three claimed macro cells in a row wins the game.
If no legal moves remain and nobody has won the macro board it is a draw
(the common tournament rule; we do not count local boards as a tiebreak).

Action encoding: ``action = local_board * 9 + cell`` for 81 actions. Both
indices are row-major, so the global (row, col) of an action is
``row = 3 * (board // 3) + cell // 3``, ``col = 3 * (board % 3) + cell % 3``.

State: 81 cells, 9 macro cells (1 / -1 won, 2 = full-draw, 0 = open), and
``active`` = the local board the mover is confined to, or -1 for "anywhere".

Observation planes (4, 9, 9): my stones, opponent stones, my won macro cells
(broadcast over the local board), opponent won macro cells, and a plane marking
the legal region -- the last one is important, it is the only way the network
can see the forced-board constraint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import Game, State, symbol
from .tictactoe import SYMMETRY_PERMS, winner_3x3

FULL = 2  # macro value for a drawn/full local board


@dataclass(frozen=True, slots=True)
class UltimateState(State):
    board: tuple[int, ...]  # 81 cells: index = local*9 + cell
    macro: tuple[int, ...]  # 9 macro cells: 1, -1, FULL, 0
    active: int             # local board the mover must play in, or -1

    @property
    def winner(self) -> int:
        return winner_3x3(tuple(0 if m == FULL else m for m in self.macro))

    @property
    def is_terminal(self) -> bool:
        return self.winner != 0 or all(m != 0 for m in self.macro)

    @property
    def outcome(self) -> Optional[int]:
        w = self.winner
        if w:
            return w
        return 0 if all(m != 0 for m in self.macro) else None

    def local(self, b: int) -> tuple[int, ...]:
        return self.board[b * 9:(b + 1) * 9]


class UltimateTicTacToe(Game):
    name = "ultimate"
    action_size = 81
    observation_shape = (5, 9, 9)

    def initial_state(self) -> UltimateState:
        return UltimateState(player=1, board=(0,) * 81, macro=(0,) * 9, active=-1)

    def legal_actions(self, state: UltimateState) -> list[int]:
        if state.is_terminal:
            return []
        boards = [state.active] if state.active >= 0 else [b for b in range(9) if state.macro[b] == 0]
        return [b * 9 + c for b in boards for c in range(9) if state.board[b * 9 + c] == 0]

    def next_state(self, state: UltimateState, action: int) -> UltimateState:
        b, c = divmod(action, 9)
        if (state.is_terminal or state.board[action] != 0 or state.macro[b] != 0
                or (state.active >= 0 and b != state.active)):
            raise ValueError(f"illegal action {action} in\n{self.to_ascii(state)}")
        board = list(state.board)
        board[action] = state.player
        macro = list(state.macro)
        local = board[b * 9:(b + 1) * 9]
        w = winner_3x3(local)
        if w:
            macro[b] = w
        elif 0 not in local:
            macro[b] = FULL
        active = c if macro[c] == 0 else -1
        return UltimateState(player=-state.player, board=tuple(board), macro=tuple(macro), active=active)

    # ---- geometry helpers -----------------------------------------------
    @staticmethod
    def action_to_rc(action: int) -> tuple[int, int]:
        b, c = divmod(action, 9)
        return 3 * (b // 3) + c // 3, 3 * (b % 3) + c % 3

    @staticmethod
    def rc_to_action(r: int, c: int) -> int:
        return (3 * (r // 3) + c // 3) * 9 + (3 * (r % 3) + c % 3)

    def board_grid(self, state: UltimateState) -> np.ndarray:
        """81 cells as a (9, 9) array in global row/col coordinates."""
        return np.array(state.board, dtype=np.int8)[_CELL_TO_ACTION].reshape(9, 9)

    # ---- network interface -----------------------------------------------
    def encode(self, state: UltimateState) -> np.ndarray:
        # Everything is a gather through the precomputed action <-> global-cell maps below: no
        # per-cell Python, no kron (the per-call overhead of numpy on 81 elements is the whole
        # cost here, so the number of calls is what matters). 8 us vs 30 us for the loop version.
        p = state.player
        board = np.array(state.board, dtype=np.int8)[_CELL_TO_ACTION] * p      # my stones +1, in global order
        macro = np.array(state.macro, dtype=np.int8)[_MACRO_OF_CELL]           # each cell's macro value
        legal = np.zeros(81, dtype=np.bool_)
        legal[self.legal_actions(state)] = True
        planes = np.stack([board == 1, board == -1, macro == p, macro == -p, legal[_CELL_TO_ACTION]])
        return planes.reshape(5, 9, 9).astype(np.float32)

    def symmetries(self, obs, policy):
        # Apply the same D4 symmetry to the macro layout and to every local
        # board. In action space that is: new[b*9+c] = old[perm[b]*9+perm[c]].
        out = []
        pol = policy.reshape(9, 9)  # [board, cell]
        for p in SYMMETRY_PERMS:
            new_pol = pol[np.ix_(p, p)].reshape(81).copy()
            # observation is in global (row, col) coords; build the 9x9 index map
            idx = np.empty((9, 9, 2), dtype=int)
            for b in range(9):
                for c in range(9):
                    r, cc = self.action_to_rc(b * 9 + c)
                    r2, c2 = self.action_to_rc(p[b] * 9 + p[c])
                    idx[r, cc] = (r2, c2)
            new_obs = obs[:, idx[..., 0], idx[..., 1]].copy()
            out.append((new_obs, new_pol))
        return out

    # ---- human I/O --------------------------------------------------------
    def to_ascii(self, state: UltimateState) -> str:
        g = self.board_grid(state)
        lines = []
        for r in range(9):
            row = []
            for c in range(9):
                row.append(symbol(int(g[r, c])))
                if c in (2, 5):
                    row.append("|")
            lines.append(" ".join(row))
            if r in (2, 5):
                lines.append("------+-------+------")
        act = "any" if state.active < 0 else str(state.active)
        macro = "".join(symbol(m, "#" if m == FULL else ".") for m in state.macro)
        lines.append(f"to move: {symbol(state.player)}  active board: {act}  macro: {macro}")
        return "\n".join(lines)

    def action_to_str(self, action: int) -> str:
        b, c = divmod(action, 9)
        return f"{b}/{c}"

    def parse_action(self, text: str) -> int:
        t = text.strip()
        if "/" in t:
            b, c = t.split("/")
            return int(b) * 9 + int(c)
        return int(t)


def _rc_of(action: int) -> tuple[int, int]:
    b, c = divmod(action, 9)
    return 3 * (b // 3) + c // 3, 3 * (b % 3) + c % 3


# global cell index (row * 9 + col) -> action, and -> the local board the cell belongs to
_CELL_TO_ACTION = np.empty(81, dtype=np.intp)
for _a in range(81):
    _r, _c = _rc_of(_a)
    _CELL_TO_ACTION[_r * 9 + _c] = _a
_MACRO_OF_CELL = _CELL_TO_ACTION // 9
