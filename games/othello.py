"""
Othello (Reversi) on an n x n board, 8 x 8 by default (``othello6`` is the 6 x 6 variant).

Rules: X (+1, black) moves first from the standard centre cross (d4/e5 O, d5/e4 X on 8 x 8).
A move places a disc on an empty cell so that it brackets at least one straight line
(horizontal, vertical or diagonal) of opponent discs between it and another disc of the
mover's; every bracketed line flips. A player with no such move must **pass**; the game ends
when neither player can move (usually a full board). Most discs wins, equal counts draw.

Action encoding: ``action = row * n + col`` (row 0 at the top, printed as ``a1`` .. like the
usual notation), plus ``n * n`` = pass. Pass is legal only when it is the only option, and it
is an explicit action because the MCTS backup flips the value sign every ply, so turns must
alternate even when one side has nothing to play.

State: two bitboards (Python ints, bit ``row * n + col``) for X and O, and the mover's legal
moves, computed once when the state is built since every caller (legal actions, mask, encode,
terminal check) needs them.

Observation planes (4, n, n): my discs, opponent discs, my legal moves, and a plane of ones.
The ones plane marks the board itself: a convolution pads the border with zeros, which in the
other planes read as "empty square", so without it a filter cannot tell an edge or corner square
(where discs are stable) from an interior one.

Symmetries: the 4 of the 8 square symmetries that map the start position onto itself (identity,
180-degree rotation, the two diagonal mirrors). The other 4 are rule symmetries too, but they
turn the start into the colour-swapped one, so the positions they produce never occur in a game.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import Game, State, symbol


@dataclass(frozen=True, slots=True)
class OthelloState(State):
    black: int      # X (+1) discs
    white: int      # O (-1) discs
    moves: int      # the mover's legal moves (bitboard)
    done: bool      # neither player can move

    @property
    def is_terminal(self) -> bool:
        return self.done

    @property
    def outcome(self) -> Optional[int]:
        if not self.done:
            return None
        diff = self.black.bit_count() - self.white.bit_count()
        return (diff > 0) - (diff < 0)

    def discs(self, player: int) -> int:
        return self.black if player == 1 else self.white


class Othello(Game):
    name = "othello"

    def __init__(self, size: int = 8):
        if size < 4 or size % 2:
            raise ValueError(f"othello needs an even board size >= 4, got {size}")
        n = self.size = size
        self.pass_action = n * n
        self.action_size = n * n + 1
        self.observation_shape = (4, n, n)
        self._full = (1 << (n * n)) - 1
        left = sum(1 << (r * n) for r in range(n))          # column 0
        right = left << (n - 1)                              # column n-1
        # (shift, mask) per direction: a positive shift moves bits towards higher indices; the
        # mask drops bits that wrapped into the opposite edge column or left the board
        self._dirs = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                mask = self._full
                if dc == 1:
                    mask &= ~left
                elif dc == -1:
                    mask &= ~right
                self._dirs.append((dr * n + dc, mask))
        self._nbytes = (n * n + 7) // 8
        self._ones = np.ones(n * n, dtype=np.uint8)
        self._perms = [_symmetry_perms(n)[k] for k in START_SYMMETRIES]

    # ---- bitboard primitives ----------------------------------------------
    @staticmethod
    def _shift(x: int, k: int, mask: int) -> int:
        return ((x << k) if k > 0 else (x >> -k)) & mask

    def _moves(self, own: int, opp: int) -> int:
        """Bitboard of the cells where the owner of ``own`` may play."""
        empty = self._full & ~(own | opp)
        shift, moves = self._shift, 0
        for k, m in self._dirs:
            x = shift(own, k, m) & opp
            for _ in range(self.size - 3):   # runs of opponent discs are at most n - 2 long
                x |= shift(x, k, m) & opp
            moves |= shift(x, k, m) & empty
        return moves

    def _flips(self, own: int, opp: int, bit: int) -> int:
        shift, flips = self._shift, 0
        for k, m in self._dirs:
            run, x = 0, shift(bit, k, m)
            while x & opp:
                run |= x
                x = shift(x, k, m)
            if x & own:
                flips |= run
        return flips

    def _make(self, player: int, black: int, white: int) -> OthelloState:
        own, opp = (black, white) if player == 1 else (white, black)
        moves = self._moves(own, opp)
        done = moves == 0 and self._moves(opp, own) == 0
        return OthelloState(player=player, black=black, white=white, moves=moves, done=done)

    # ---- rules ------------------------------------------------------------
    def initial_state(self) -> OthelloState:
        n, m = self.size, self.size // 2
        bit = lambda r, c: 1 << (r * n + c)
        return self._make(1, bit(m - 1, m) | bit(m, m - 1), bit(m - 1, m - 1) | bit(m, m))

    def legal_actions(self, state: OthelloState) -> list[int]:
        if state.done:
            return []
        if not state.moves:
            return [self.pass_action]
        x, out = state.moves, []
        while x:
            low = x & -x
            out.append(low.bit_length() - 1)
            x ^= low
        return out

    def next_state(self, state: OthelloState, action: int) -> OthelloState:
        p = state.player
        if action == self.pass_action:
            if state.done or state.moves:
                raise ValueError(f"pass is only legal without another move in\n{self.to_ascii(state)}")
            return self._make(-p, state.black, state.white)
        if state.done or not (0 <= action < self.pass_action) or not (state.moves >> action) & 1:
            raise ValueError(f"illegal action {action} in\n{self.to_ascii(state)}")
        bit = 1 << action
        own, opp = state.discs(p), state.discs(-p)
        flips = self._flips(own, opp, bit)
        own, opp = own | bit | flips, opp & ~flips
        black, white = (own, opp) if p == 1 else (opp, own)
        return self._make(-p, black, white)

    def score(self, state: OthelloState) -> tuple[int, int]:
        """Disc counts ``(X, O)``."""
        return state.black.bit_count(), state.white.bit_count()

    # ---- network interface ------------------------------------------------
    def _plane(self, x: int) -> np.ndarray:
        raw = np.frombuffer(x.to_bytes(self._nbytes, "little"), dtype=np.uint8)
        return np.unpackbits(raw, bitorder="little")[: self.size * self.size]

    def encode(self, state: OthelloState) -> np.ndarray:
        p = state.player
        planes = np.stack([self._plane(state.discs(p)), self._plane(state.discs(-p)), self._plane(state.moves),
                           self._ones])
        return planes.reshape(self.observation_shape).astype(np.float32)

    def symmetries(self, obs, policy):
        # the start-preserving symmetries (see the module docstring); pass maps to itself
        n2 = self.size * self.size
        flat = obs.reshape(obs.shape[0], n2)
        out = []
        for perm in self._perms:
            act = np.append(perm, n2)
            out.append((flat[:, perm].reshape(obs.shape).copy(), policy[act].copy()))
        return out

    # ---- human I/O --------------------------------------------------------
    def to_ascii(self, state: OthelloState) -> str:
        n = self.size
        lines = ["   " + " ".join("abcdefghijklmnop"[:n])]
        for r in range(n):
            row = []
            for c in range(n):
                i = r * n + c
                if (state.black >> i) & 1:
                    row.append(symbol(1))
                elif (state.white >> i) & 1:
                    row.append(symbol(-1))
                else:
                    row.append("*" if (state.moves >> i) & 1 and not state.done else ".")
            lines.append(f"{r + 1:>2} " + " ".join(row))
        x, o = self.score(state)
        lines.append(f"to move: {symbol(state.player)}  discs X {x} - O {o}  (* = legal move)")
        return "\n".join(lines)

    def action_to_str(self, action: int) -> str:
        if action == self.pass_action:
            return "pass"
        r, c = divmod(action, self.size)
        return f"{'abcdefghijklmnop'[c]}{r + 1}"

    def parse_action(self, text: str) -> int:
        t = text.strip().lower()
        if t == "pass":
            return self.pass_action
        if t.isdigit():
            return int(t)
        c, r = "abcdefghijklmnop".index(t[0]), int(t[1:]) - 1
        if not (0 <= c < self.size and 0 <= r < self.size):
            raise ValueError(f"{text!r} is off the board")
        return r * self.size + c


class Othello6(Othello):
    name = "othello6"

    def __init__(self):
        super().__init__(size=6)


# indices into ``_symmetry_perms``: identity, rot180, transpose, anti-transpose
START_SYMMETRIES = (0, 2, 6, 7)


def _symmetry_perms(n: int) -> list[np.ndarray]:
    """The 8 symmetries of the n x n square as cell permutations (new[i] = old[perm[i]]):
    identity, rot90, rot180, rot270, two mirrors, transpose, anti-transpose."""
    m = n - 1
    maps = [lambda r, c: (r, c), lambda r, c: (c, m - r), lambda r, c: (m - r, m - c), lambda r, c: (m - c, r),
            lambda r, c: (r, m - c), lambda r, c: (m - r, c), lambda r, c: (c, r), lambda r, c: (m - c, m - r)]
    perms = []
    for f in maps:
        perm = np.empty(n * n, dtype=np.int64)
        for i in range(n * n):
            rr, cc = f(*divmod(i, n))
            perm[i] = rr * n + cc
        perms.append(perm)
    return perms
