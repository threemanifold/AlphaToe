import numpy as np
import pytest

from games import Connect2, TicTacToe, UltimateTicTacToe, make_game
from games.ultimate_tictactoe import FULL
from agents import MinimaxAgent, RandomAgent, play_game


def enumerate_states(game):
    """BFS over the whole reachable game tree. Returns set of states."""
    start = game.initial_state()
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for s in frontier:
            for a in game.legal_actions(s):
                t = game.next_state(s, a)
                if t not in seen:
                    seen.add(t)
                    nxt.append(t)
        frontier = nxt
    return seen


def count_tree_nodes(game, state=None):
    """Game-tree size without transposition merging (every path is a node)."""
    state = state or game.initial_state()
    outcomes = {1: 0, -1: 0, 0: 0}
    if state.is_terminal:
        outcomes[state.outcome] += 1
        return 1, outcomes
    n = 1
    for a in game.legal_actions(state):
        m, o = count_tree_nodes(game, game.next_state(state, a))
        n += m
        for k in o:
            outcomes[k] += o[k]
    return n, outcomes


def test_connect2_state_space_matches_blog_post():
    # https://joshvarty.github.io/AlphaZero/ says "53 states, 24 terminal".
    # That is the size of the game *tree* (paths, no transposition merging).
    # The blog lists 12 wins / 8 losses / 4 draws; actual tree count is
    # 12 wins / 4 losses / 8 draws (the post swapped the last two).
    g = Connect2()
    n, outcomes = count_tree_nodes(g)
    assert n == 53
    assert outcomes == {1: 12, -1: 4, 0: 8}
    # Distinct positions (what a transposition table would see):
    states = enumerate_states(g)
    assert len(states) == 32
    terminal = [s for s in states if s.is_terminal]
    assert len(terminal) == 9


def test_tictactoe_state_space_is_the_classic_5478():
    g = TicTacToe()
    states = enumerate_states(g)
    assert len(states) == 5478
    terminal = [s for s in states if s.is_terminal]
    outcomes = [s.outcome for s in terminal]
    assert outcomes.count(1) == 626 and outcomes.count(-1) == 316 and outcomes.count(0) == 16


def test_connect2_first_player_wins_with_perfect_play():
    g = Connect2()
    mm = MinimaxAgent(seed=0)
    _, info = mm.act(g, g.initial_state())
    assert info["value"] == 1.0  # center moves win
    assert set(np.flatnonzero(info["policy"])) == {1, 2}


def test_tictactoe_is_a_draw_with_perfect_play():
    g = TicTacToe()
    mm = MinimaxAgent(seed=0)
    _, info = mm.act(g, g.initial_state())
    assert info["value"] == 0.0
    outcome, _ = play_game(g, {1: mm, -1: MinimaxAgent(seed=1)})
    assert outcome == 0


@pytest.mark.parametrize("name", ["connect2", "tictactoe", "ultimate", "othello6", "othello"])
def test_generic_contract(name):
    g = make_game(name)
    rng = np.random.default_rng(0)
    for _ in range(30):
        s = g.initial_state()
        assert s.player == 1
        while not s.is_terminal:
            legal = g.legal_actions(s)
            mask = g.legal_mask(s)
            assert mask.sum() == len(legal) and mask.dtype == bool
            assert all(0 <= a < g.action_size for a in legal)
            obs = g.encode(s)
            assert obs.shape == g.observation_shape and obs.dtype == np.float32
            # illegal action raises, state is not mutated
            illegal = [a for a in range(g.action_size) if a not in legal]
            if illegal:
                before = s
                with pytest.raises(ValueError):
                    g.next_state(s, illegal[0])
                assert s == before
            a = int(rng.choice(legal))
            t = g.next_state(s, a)
            assert t.player == -s.player
            assert hash(t) == hash(g.next_state(s, a))  # deterministic, hashable
            s = t
        assert g.legal_actions(s) == []
        assert s.outcome in (1, -1, 0)
        assert g.reward(s, 1) == -g.reward(s, -1)


@pytest.mark.parametrize("name", ["connect2", "tictactoe", "ultimate", "othello6", "othello"])
def test_symmetries_are_consistent(name):
    """Applying the symmetry to obs and policy must keep them aligned:
    the policy mass on a cell must move with the stone planes."""
    g = make_game(name)
    rng = np.random.default_rng(1)
    for _ in range(10):
        s = g.initial_state()
        for _ in range(rng.integers(0, 6)):
            if s.is_terminal:
                break
            s = g.next_state(s, int(rng.choice(g.legal_actions(s))))
        if s.is_terminal:
            continue
        obs = g.encode(s)
        legal = g.legal_mask(s).astype(np.float32)
        syms = g.symmetries(obs, legal)
        for o, p in syms:
            assert o.shape == obs.shape and p.shape == legal.shape
            assert np.isclose(p.sum(), legal.sum())
            # a legal cell is always empty: no stone in planes 0/1 where p>0
            if name == "connect2":
                occupied = o[0] + o[1]
                assert np.all(occupied[p > 0] == 0)
            elif name == "tictactoe":
                occupied = (o[0] + o[1]).reshape(9)
                assert np.all(occupied[p > 0] == 0)
            elif name.startswith("othello"):
                # plane 2 is the legal plane; it must equal the permuted policy (pass is not a cell)
                assert np.array_equal(o[2].reshape(-1), p[:-1])
            else:
                # plane 4 is the legal plane; it must equal the permuted policy
                grid = np.zeros((9, 9), np.float32)
                for a in np.flatnonzero(p):
                    grid[g.action_to_rc(int(a))] = 1
                assert np.array_equal(grid, o[4])
        # identity first, and the symmetry group has the right size
        assert np.array_equal(syms[0][0], obs)
        assert len(syms) == {"connect2": 2, "tictactoe": 8, "ultimate": 8, "othello6": 4, "othello": 4}[name]


def test_ultimate_rules_send_opponent_to_matching_board():
    g = UltimateTicTacToe()
    s = g.initial_state()
    assert s.active == -1 and len(g.legal_actions(s)) == 81
    s = g.next_state(s, 4 * 9 + 0)      # centre board, top-left cell -> opponent to board 0
    assert s.active == 0
    assert g.legal_actions(s) == [0 * 9 + c for c in range(9)]
    with pytest.raises(ValueError):
        g.next_state(s, 4 * 9 + 1)


def test_ultimate_won_board_frees_the_mover():
    g = UltimateTicTacToe()
    board = [0] * 81
    board[0 * 9 + 0] = board[0 * 9 + 1] = 1          # X has two in board 0's top row
    board[4 * 9 + 4] = board[4 * 9 + 5] = -1         # some O stones elsewhere
    s = g.initial_state().__class__(player=1, board=tuple(board), macro=(0,) * 9, active=0)
    s = g.next_state(s, 0 * 9 + 2)                   # X completes board 0 -> O sent to board 2
    assert s.macro[0] == 1 and s.active == 2 and not s.is_terminal
    assert g.legal_actions(s) == [2 * 9 + c for c in range(9)]
    s2 = g.next_state(s, 2 * 9 + 0)                  # O plays cell 0 -> board 0 is won -> X free
    assert s2.active == -1
    legal = g.legal_actions(s2)
    assert legal and all(a // 9 != 0 for a in legal)
    assert len(legal) == 81 - 3 - 2 - 1 - 6          # minus stones, minus rest of board 0


def test_ultimate_macro_win_and_full_board_marker():
    g = UltimateTicTacToe()
    s = g.initial_state()
    # Construct a state directly: X owns macro 0,1 ; play to win macro 2.
    board = [0] * 81
    macro = [1, 1, 0, 0, 0, 0, 0, 0, 0]
    board[2 * 9 + 0] = board[2 * 9 + 1] = 1
    s = s.__class__(player=1, board=tuple(board), macro=tuple(macro), active=2)
    assert not s.is_terminal
    t = g.next_state(s, 2 * 9 + 2)
    assert t.is_terminal and t.outcome == 1 and g.reward(t, -1) == -1
    # drawn local board gets FULL marker and doesn't count for anyone
    board = [0] * 81
    board[0:9] = [1, -1, 1, 1, -1, -1, -1, 1, 0]
    s = s.__class__(player=1, board=tuple(board), macro=(0,) * 9, active=0)
    t = g.next_state(s, 8)
    assert t.macro[0] == FULL and t.winner == 0 and not t.is_terminal


def test_random_games_terminate_and_play_game_history():
    for name in ["connect2", "tictactoe", "ultimate"]:
        g = make_game(name)
        outcome, hist = play_game(g, {1: RandomAgent(0), -1: RandomAgent(1)})
        assert outcome in (1, -1, 0)
        assert len(hist) >= 1
        s0, a0, info = hist[0]
        assert s0 == g.initial_state() and "policy" in info


# ----------------------------------------------------------------- Ultimate encode

def _ultimate_encode_reference(game, state):
    """The original per-cell implementation (loop + kron), kept as the definition of the planes."""
    g = np.zeros((9, 9), dtype=np.int8)
    for a, v in enumerate(state.board):
        g[game.action_to_rc(a)] = v
    p = state.player
    g = g.astype(np.float32) * p
    macro = np.asarray(state.macro).reshape(3, 3)
    mine = np.kron((macro == p).astype(np.float32), np.ones((3, 3), np.float32))
    theirs = np.kron((macro == -p).astype(np.float32), np.ones((3, 3), np.float32))
    legal = np.zeros((9, 9), np.float32)
    for a in game.legal_actions(state):
        legal[game.action_to_rc(a)] = 1.0
    return np.stack([(g == 1), (g == -1), mine, theirs, legal]).astype(np.float32)


def test_ultimate_encode_and_grid_match_the_reference():
    g = UltimateTicTacToe()
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(40):
        s = g.initial_state()
        while True:
            obs = g.encode(s)
            assert obs.dtype == np.float32 and obs.shape == g.observation_shape
            assert np.array_equal(obs, _ultimate_encode_reference(g, s))
            grid = g.board_grid(s)
            assert grid.dtype == np.int8 and all(grid[g.action_to_rc(a)] == v for a, v in enumerate(s.board))
            n += 1
            if s.is_terminal:
                break
            s = g.next_state(s, int(rng.choice(g.legal_actions(s))))
    assert n > 1500
    # a hand-built state: O to move, confined to board 4, with one board won by each side and one full
    board = [0] * 81
    board[0:9] = [1, 1, 1, -1, -1, 0, 0, 0, 0]           # board 0 won by X
    board[9:18] = [-1, -1, -1, 1, 1, 0, 0, 0, 0]         # board 1 won by O
    board[18:27] = [1, -1, 1, 1, -1, -1, -1, 1, 1]       # board 2 full, drawn
    s = type(g.initial_state())(player=-1, board=tuple(board), macro=(1, -1, FULL, 0, 0, 0, 0, 0, 0), active=4)
    obs = g.encode(s)
    assert np.array_equal(obs, _ultimate_encode_reference(g, s))
    assert obs[2, 0:3, 3:6].all() and obs[2].sum() == 9       # "mine" for O = board 1 = macro row 0, col 1
    assert obs[3, 0:3, 0:3].all() and obs[3].sum() == 9       # X's board 0
    assert obs[4, 3:6, 3:6].sum() == 9 and obs[4].sum() == 9  # legal region = board 4 only
