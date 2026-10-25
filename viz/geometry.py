"""
Maps between the abstract action space of each game and a 2-D grid of cells,
so one renderer (matplotlib or pygame) can draw every game.

A ``BoardGeometry`` tells the renderer:
* ``rows, cols``: grid size in cells,
* ``cell_value(state, r, c)``: stone at a grid cell (1 / -1 / 0),
* ``action_at(r, c)`` / ``rc_of(action)``: the action <-> cell mapping,
* ``thick_lines``: grid lines to draw heavier (sub-board borders),
* ``highlight_cells(state)``: cells the mover may play in (active region),
* ``macro_marks(state)``: big overlay marks (won sub-boards) as
  ``(row0, col0, size, value)`` tuples,
* ``stone``: ``"mark"`` (X / O) or ``"disc"`` (filled discs, Othello),
* ``pass_action``: an action with no cell (``rc_of`` returns ``None`` for it),
* ``status(state)``: an extra line for the side panel (e.g. the disc count).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from games import Connect2, Game, Othello, TicTacToe, UltimateTicTacToe
from games.ultimate_tictactoe import FULL


@dataclass
class BoardGeometry:
    rows: int
    cols: int
    action_at: Callable[[int, int], int]
    rc_of: Callable[[int], tuple[int, int] | None]
    cell_value: Callable[[object, int, int], int]
    thick_lines: tuple[int, ...] = ()
    highlight_cells: Callable[[object], set[tuple[int, int]]] = field(default=lambda s: set())
    macro_marks: Callable[[object], list[tuple[int, int, int, int]]] = field(default=lambda s: [])
    stone: str = "mark"
    pass_action: int | None = None
    status: Callable[[object], str] = field(default=lambda s: "")


def geometry_for(game: Game) -> BoardGeometry:
    if isinstance(game, Connect2):
        return BoardGeometry(
            rows=1, cols=4,
            action_at=lambda r, c: c,
            rc_of=lambda a: (0, a),
            cell_value=lambda s, r, c: s.board[c],
        )
    if isinstance(game, TicTacToe):
        return BoardGeometry(
            rows=3, cols=3,
            action_at=lambda r, c: r * 3 + c,
            rc_of=lambda a: divmod(a, 3),
            cell_value=lambda s, r, c: s.board[r * 3 + c],
        )
    if isinstance(game, UltimateTicTacToe):
        def highlight(s):
            if s.is_terminal:
                return set()
            boards = [s.active] if s.active >= 0 else [b for b in range(9) if s.macro[b] == 0]
            return {UltimateTicTacToe.action_to_rc(b * 9 + c) for b in boards for c in range(9)}

        def marks(s):
            return [(3 * (b // 3), 3 * (b % 3), 3, m) for b, m in enumerate(s.macro) if m in (1, -1, FULL)]

        return BoardGeometry(
            rows=9, cols=9,
            action_at=UltimateTicTacToe.rc_to_action,
            rc_of=UltimateTicTacToe.action_to_rc,
            cell_value=lambda s, r, c: s.board[UltimateTicTacToe.rc_to_action(r, c)],
            thick_lines=(3, 6),
            highlight_cells=highlight,
            macro_marks=marks,
        )
    if isinstance(game, Othello):
        n = game.size

        def legal_cells(s):
            return set() if s.is_terminal else {divmod(a, n) for a in game.legal_actions(s) if a != game.pass_action}

        def status(s):
            x, o = game.score(s)
            return f"discs  X {x} - O {o}"

        return BoardGeometry(
            rows=n, cols=n,
            action_at=lambda r, c: r * n + c,
            rc_of=lambda a: None if a == game.pass_action else divmod(a, n),
            cell_value=lambda s, r, c: ((s.black >> (r * n + c)) & 1) - ((s.white >> (r * n + c)) & 1),
            highlight_cells=legal_cells,
            stone="disc",
            pass_action=game.pass_action,
            status=status,
        )
    raise TypeError(f"no geometry registered for {game!r}")
