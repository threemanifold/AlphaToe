import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from agents import HumanAgent, RandomAgent
from games import Othello, make_game
from games.othello import _symmetry_perms


def perft(game, state, depth):
    if depth == 0 or state.is_terminal:
        return 1
    return sum(perft(game, game.next_state(state, a), depth - 1) for a in game.legal_actions(state))


def test_perft_matches_the_published_counts():
    # leaf counts from the 8x8 start position (OEIS A124004)
    g = make_game("othello")
    assert [perft(g, g.initial_state(), d) for d in range(1, 7)] == [4, 12, 56, 244, 1396, 8200]


@pytest.mark.parametrize("name, size", [("othello", 8), ("othello6", 6)])
def test_start_position(name, size):
    g = make_game(name)
    s = g.initial_state()
    assert g.size == size and g.action_size == size * size + 1
    assert g.score(s) == (2, 2) and s.player == 1
    m = size // 2
    # X's four opening moves, symmetric around the centre
    assert {g.action_to_str(a) for a in g.legal_actions(s)} == {
        g.action_to_str(r * size + c) for r, c in [(m - 2, m - 1), (m - 1, m - 2), (m, m + 1), (m + 1, m)]}


def test_a_move_flips_every_bracketed_line():
    g = Othello()
    #   a b c d e f
    # 1 . . . . . .
    # 2 . X . X . X
    # 3 . . O O O .
    # 4 . . . * . .     X plays d4: three lines meet there
    bit = lambda sq: 1 << g.parse_action(sq)
    black = bit("b2") | bit("d2") | bit("f2")
    white = bit("c3") | bit("d3") | bit("e3")
    s = g._make(1, black, white)   # X to move; d4 brackets c3 (to b2), d3 (to d2), e3 (to f2)
    t = g.next_state(s, g.parse_action("d4"))
    assert t.white == 0 and g.score(t) == (7, 0)
    assert t.is_terminal and t.outcome == 1   # O has no disc left: nobody can move


def test_forced_pass_and_game_over_with_empty_cells():
    g = Othello()
    bit = lambda sq: 1 << g.parse_action(sq)
    s = g._make(-1, bit("a1"), bit("b1"))     # O to move but cannot bracket anything
    assert not s.is_terminal and g.legal_actions(s) == [g.pass_action]
    with pytest.raises(ValueError):
        g.next_state(s, g.parse_action("c1"))
    t = g.next_state(s, g.pass_action)
    assert t.player == 1 and g.legal_actions(t) == [g.parse_action("c1")]
    with pytest.raises(ValueError):
        g.next_state(t, g.pass_action)           # pass is illegal when a move exists
    u = g.next_state(t, g.parse_action("c1"))
    assert u.is_terminal and u.outcome == 1 and g.score(u) == (3, 0)
    assert g.legal_actions(u) == []


def test_draw_on_equal_counts():
    g = Othello(size=4)
    full = (1 << 16) - 1
    black = sum(1 << i for i in range(8))
    s = g._make(1, black, full & ~black)
    assert s.is_terminal and s.outcome == 0


def test_encode_is_from_the_movers_view():
    g = make_game("othello6")
    s = g.next_state(g.initial_state(), g.legal_actions(g.initial_state())[0])
    obs = g.encode(s)          # O to move: plane 0 = O's discs
    assert obs.shape == (4, 6, 6) and obs[3].min() == 1     # plane 3: the board (ones)
    assert obs[0].sum() == g.score(s)[1] and obs[1].sum() == g.score(s)[0]
    assert np.array_equal(obs[2].reshape(-1), g.legal_mask(s)[:-1].astype(np.float32))


def test_action_strings_round_trip():
    g = Othello()
    for a in range(g.action_size):
        assert g.parse_action(g.action_to_str(a)) == a
    assert g.action_to_str(g.pass_action) == "pass"


def test_pygame_human_passes_with_a_click():
    g = Othello()
    from viz.pygame_ui import GameWindow
    win = GameWindow(g, {1: RandomAgent(0), -1: HumanAgent()})
    try:
        bit = lambda sq: 1 << g.parse_action(sq)
        win.state = g._make(-1, bit("a1"), bit("b1"))
        assert win.human_to_move() and win.must_pass()
        win._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=win._cell_rect(7, 7).center))
        assert win.history[-1][1] == g.pass_action and win.state.player == 1
        win._draw()   # the pass line in the panel renders
    finally:
        pygame.quit()


# ---- reference engine ------------------------------------------------------------------------
# Deliberately naive and independent of the bitboards: a 2-D list, walking square by square.

DIRS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def ref_initial(n):
    b = [[0] * n for _ in range(n)]
    m = n // 2
    b[m - 1][m - 1] = b[m][m] = -1
    b[m - 1][m] = b[m][m - 1] = 1
    return b


def ref_flips(b, p, r, c):
    """Discs flipped by ``p`` playing at (r, c); empty if the move is illegal."""
    n, out = len(b), []
    if b[r][c] != 0:
        return out
    for dr, dc in DIRS:
        run, rr, cc = [], r + dr, c + dc
        while 0 <= rr < n and 0 <= cc < n and b[rr][cc] == -p:
            run.append((rr, cc))
            rr, cc = rr + dr, cc + dc
        if run and 0 <= rr < n and 0 <= cc < n and b[rr][cc] == p:
            out += run
    return out


def ref_moves(b, p):
    n = len(b)
    return [r * n + c for r in range(n) for c in range(n) if ref_flips(b, p, r, c)]


def ref_play(b, p, a):
    n = len(b)
    r, c = divmod(a, n)
    b = [row[:] for row in b]
    for rr, cc in ref_flips(b, p, r, c) + [(r, c)]:
        b[rr][cc] = p
    return b


def to_board(g, s):
    n = g.size
    return [[((s.black >> (r * n + c)) & 1) - ((s.white >> (r * n + c)) & 1) for c in range(n)] for r in range(n)]


@pytest.mark.parametrize("name, n_games", [("othello6", 300), ("othello", 300)])
def test_matches_the_reference_engine_on_random_games(name, n_games):
    g = make_game(name)
    rng = np.random.default_rng(7)
    passes = 0
    for _ in range(n_games):
        s, b, p = g.initial_state(), ref_initial(g.size), 1
        while True:
            assert to_board(g, s) == b and s.player == p
            moves = ref_moves(b, p)
            done = not moves and not ref_moves(b, -p)
            assert s.is_terminal == done
            if done:
                diff = sum(map(sum, b))
                assert s.outcome == (diff > 0) - (diff < 0)
                break
            if moves:
                assert g.legal_actions(s) == moves
                a = int(rng.choice(moves))
                b = ref_play(b, p, a)
            else:
                assert g.legal_actions(s) == [g.pass_action]
                a = g.pass_action
                passes += 1
            s, p = g.next_state(s, a), -p
    assert passes > 0   # the games did exercise passing


def transform(g, s, perm):
    """``s`` under the board symmetry ``perm`` (new cell i holds old cell perm[i])."""
    move = lambda x: sum(1 << i for i, j in enumerate(perm) if (x >> int(j)) & 1)
    return g._make(s.player, move(s.black), move(s.white))


@pytest.mark.parametrize("name", ["othello6", "othello"])
def test_rules_are_invariant_under_the_board_symmetries(name):
    """Rotating / mirroring a position rotates / mirrors its legal moves and the result of every
    move: a wrong edge mask in one direction breaks this."""
    g = make_game(name)
    rng = np.random.default_rng(3)
    n2 = g.size * g.size
    for _ in range(40):
        s = g.initial_state()
        for _ in range(int(rng.integers(0, 40))):
            if s.is_terminal:
                break
            s = g.next_state(s, int(rng.choice(g.legal_actions(s))))
        for perm in _symmetry_perms(g.size):    # all 8: the rules have every symmetry of the square
            inv = np.argsort(perm)              # old cell j sits at new cell inv[j]
            t = transform(g, s, perm)
            assert t.is_terminal == s.is_terminal
            assert np.array_equal(g.legal_mask(t)[:n2], g.legal_mask(s)[:n2][perm])
            for a in g.legal_actions(s):
                a2 = a if a == g.pass_action else int(inv[a])
                assert g.next_state(t, a2) == transform(g, g.next_state(s, a), perm)


@pytest.mark.parametrize("name", ["othello6", "othello"])
def test_augmentation_uses_only_the_start_preserving_symmetries(name):
    """Every symmetry used for training maps the start position onto itself, so augmented
    positions are reachable in a real game; the 90-degree rotations (colour-swapped start) are out."""
    g = make_game(name)
    s = g.initial_state()
    assert len(g._perms) == 4
    for perm in g._perms:
        assert transform(g, s, perm) == s
    others = [p for p in _symmetry_perms(g.size) if not any(np.array_equal(p, q) for q in g._perms)]
    assert len(others) == 4 and all(transform(g, s, p) != s for p in others)
