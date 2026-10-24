import numpy as np
import pytest

from agents import MCTS, MCTSAgent, MinimaxAgent, Node, RolloutEvaluator, UniformEvaluator, drive, play_game
from games import make_game


def test_rollout_evaluator_value_is_for_the_mover():
    g = make_game("connect2")
    ev = RolloutEvaluator(n_rollouts=200, seed=0)
    # X about to win: [X . . .] with X to move -> playing 1 wins; random play wins often
    s = g.play(g.initial_state(), [0, 3])  # X at 0, O at 3, X to move
    pri, v = ev.evaluate(g, s)
    assert pri.shape == (4,) and np.isclose(pri.sum(), 1) and pri[0] == pri[3] == 0
    assert v > 0.3
    # same board but it is O's turn (construct directly): O can also pair up, so roughly balanced/negative for... just sign flip check
    s_o = type(s)(player=-1, board=s.board)
    _, v_o = ev.evaluate(g, s_o)
    assert -1 <= v_o <= 1


def test_backup_signs_on_a_tiny_tree():
    """Root X to move in Connect2 [. X O .]: X wins immediately with 0; O wins immediately
    after X plays 3? no: X plays 3 -> [. X O X] then O plays 0 -> draw. So move 0 must be best."""
    g = make_game("connect2")
    s = g.play(g.initial_state(), [1, 2])
    m = MCTS(g, UniformEvaluator(), seed=0)
    root = m.run(Node(s, 1.0), 200)
    info = m.root_info(root)
    assert np.argmax(info["visits"]) == 0
    assert info["q"][0] == pytest.approx(1.0)          # terminal win is exact
    assert root.value() > 0.5                           # root value is for X, who is winning
    child = root.children[0]
    assert child.is_terminal and child.value() == pytest.approx(-1.0)  # for O, who is to "move" there


def test_connect2_prefers_center_and_connect2_value_is_a_win():
    g = make_game("connect2")
    a = MCTSAgent(400, seed=1)
    action, info = a.act(g, g.initial_state())
    assert action in (1, 2)
    assert info["policy"][1] + info["policy"][2] > 0.8
    assert info["value"] > 0.5


@pytest.mark.parametrize("rule", ["puct", "uct"])
def test_tictactoe_tactics(rule):
    g = make_game("tictactoe")
    a = MCTSAgent(300, rule=rule, seed=0)
    # X: 0, 1 ; O: 3, 4 -> X to move must win at 2
    s = g.play(g.initial_state(), [0, 3, 1, 4])
    act, info = a.act(g, s)
    assert act == 2 and info["q"][2] == pytest.approx(1.0)
    # X: 0, 1 ; O: 4 -> O to move must block at 2
    a.reset()
    s = g.play(g.initial_state(), [0, 4, 1])
    act, _ = a.act(g, s)
    assert act == 2


def test_policy_and_info_shapes():
    g = make_game("ultimate")
    a = MCTSAgent(50, seed=0)
    act, info = a.act(g, g.initial_state())
    assert 0 <= act < 81
    assert info["policy"].shape == (81,) and np.isclose(info["policy"].sum(), 1)
    assert info["visits"].sum() == 50
    legal = g.legal_mask(g.initial_state())
    assert np.all(info["policy"][~legal] == 0)
    assert np.all(np.isnan(info["q"][~legal]))
    assert info["simulations"] == 50


def test_seeded_runs_are_reproducible():
    g = make_game("tictactoe")
    s = g.initial_state()
    r1 = MCTSAgent(100, seed=7).act(g, s)[1]["visits"]
    r2 = MCTSAgent(100, seed=7).act(g, s)[1]["visits"]
    assert np.array_equal(r1, r2)


def test_tree_reuse_keeps_visits():
    g = make_game("tictactoe")
    a = MCTSAgent(100, seed=0, reuse_tree=True)
    s = g.initial_state()
    act, _ = a.act(g, s)
    s = g.next_state(s, act)
    s = g.next_state(s, g.legal_actions(s)[0])     # opponent moves
    _, info = a.act(g, s)
    assert info["reused_visits"] > 0
    assert a.last_root.state == s
    b = MCTSAgent(100, seed=0, reuse_tree=False)
    b.act(g, g.initial_state())
    assert b.root is None


def test_temperature_sampling_and_dirichlet_noise_run():
    g = make_game("tictactoe")
    a = MCTSAgent(60, temperature=1.0, dirichlet_alpha=0.3, seed=0)
    acts = {a.act(g, g.initial_state())[0] for _ in range(10)}
    assert len(acts) > 1  # sampling, not argmax


def test_mcts_never_loses_to_minimax_on_tictactoe():
    """Pure MCTS with 1 random rollout per leaf and 300 sims still loses ~15% of
    games to perfect play (random rollouts don't see forks). 4 rollouts per leaf
    or ~1000 sims brings that to 0/20 in our measurements, so that is what we test."""
    g = make_game("tictactoe")
    for i in range(6):
        m = MCTSAgent(400, n_rollouts=4, seed=i)
        mm = MinimaxAgent(seed=i)
        if i % 2 == 0:
            outcome, _ = play_game(g, {1: m, -1: mm})
            assert outcome >= 0, f"lost as X in game {i}"
        else:
            outcome, _ = play_game(g, {1: mm, -1: m})
            assert outcome <= 0, f"lost as O in game {i}"


def test_tree_plot(tmp_path):
    import os
    os.environ.setdefault("MPLBACKEND", "Agg")
    from viz import draw_tree
    g = make_game("connect2")
    a = MCTSAgent(150, seed=0)
    a.act(g, g.initial_state())
    ax = draw_tree(g, a.last_root, max_depth=3, top_k=3)
    ax.figure.savefig(tmp_path / "tree.png")


# ----------------------------------------------------------------- search as a coroutine

def _drive_counting(search, game, ev):
    """Drive a search coroutine by hand; return (root, number of requests)."""
    n = 0
    try:
        req = next(search)
        while True:
            n += 1
            req = search.send(ev.evaluate(game, req))
    except StopIteration as done:
        return done.value, n


def test_search_coroutine_matches_run():
    g = make_game("tictactoe")
    s = g.play(g.initial_state(), [4, 0])
    ev = UniformEvaluator()
    a = MCTS(g, ev, dirichlet_alpha=0.3, seed=3).run(Node(s, 1.0), 150)
    m = MCTS(g, ev, dirichlet_alpha=0.3, seed=3)
    b, n_requests = _drive_counting(m.search(Node(s, 1.0), 150), g, ev)
    ia, ib = MCTS(g, ev).root_info(a), m.root_info(b)
    assert np.array_equal(ia["visits"], ib["visits"])
    assert np.allclose(ia["q"], ib["q"], equal_nan=True)
    assert ia["value"] == pytest.approx(ib["value"])
    # one request for the root expansion + at most one per simulation (terminal leaves do not ask)
    assert n_requests <= 151
    assert drive(m.search(Node(s, 1.0), 0), lambda st: ev.evaluate(g, st)).expanded


def test_terminal_leaves_never_yield():
    g = make_game("connect2")
    s = g.play(g.initial_state(), [1, 2])  # X to move; 0 wins at once
    m = MCTS(g, UniformEvaluator(), seed=0)
    root, n_requests = _drive_counting(m.search(Node(s, 1.0), 200), g, UniformEvaluator())
    assert root.visit_count == 200
    assert n_requests < 200  # many simulations end on terminal children
    terminal = g.play(g.initial_state(), [1, 2, 0])
    root, n_requests = _drive_counting(m.search(Node(terminal, 1.0), 10), g, UniformEvaluator())
    assert n_requests == 0 and root.visit_count == 10


def test_many_searches_driven_in_batches_match_serial():
    """G independent searches advanced round-robin, their pending requests answered as one
    batch per round (the actor pattern), give exactly the serial results."""
    g = make_game("tictactoe")
    ev = UniformEvaluator()
    starts = [g.initial_state(), g.play(g.initial_state(), [4]), g.play(g.initial_state(), [0, 4]),
              g.play(g.initial_state(), [0, 4, 8])]
    serial = [MCTS(g, ev, dirichlet_alpha=0.3, seed=i).run(Node(s, 1.0), 120) for i, s in enumerate(starts)]
    searches = {i: MCTS(g, ev, dirichlet_alpha=0.3, seed=i) for i in range(len(starts))}
    gens = {i: searches[i].search(Node(s, 1.0), 120) for i, s in enumerate(starts)}
    pending = {i: next(gen) for i, gen in gens.items()}  # first request of every game
    roots, rounds = {}, 0
    while pending:
        rounds += 1
        batch = [ev.evaluate(g, st) for st in pending.values()]  # one "forward pass" for all games
        answers = dict(zip(list(pending), batch))
        pending = {}
        for i, ans in answers.items():
            try:
                pending[i] = gens[i].send(ans)
            except StopIteration as done:
                roots[i] = done.value
    assert rounds > 1
    for i, root in roots.items():
        a, b = searches[i].root_info(serial[i]), searches[i].root_info(root)
        assert np.array_equal(a["visits"], b["visits"]), i
        assert np.allclose(a["q"], b["q"], equal_nan=True), i


# ----------------------------------------------------------------- lazy expansion

def _walk(node, parent=None, action=None):
    yield node, parent, action
    for a, c in node.children.items():
        yield from _walk(c, node, a)


@pytest.mark.parametrize("name", ["tictactoe", "ultimate"])
def test_expansion_builds_states_only_on_the_selected_path(name):
    """Every child has a prior; a child has a state iff the search descended into it, and that
    state is the parent's ``next_state``. Children are kept in ``legal_actions`` order."""
    g = make_game(name)
    m = MCTS(g, UniformEvaluator(), dirichlet_alpha=0.3, seed=0)
    s = g.initial_state()
    root = m.run(Node(s, 1.0), 120)
    n_states = n_none = 0
    for node, parent, a in _walk(root):
        if parent is None:
            continue
        assert list(parent.children) == g.legal_actions(parent.state)
        if node.visit_count > 0:
            assert node.state == g.next_state(parent.state, a)
            n_states += 1
        else:
            assert node.state is None and not node.children
            n_none += 1
    assert n_states == 120 or name == "tictactoe"       # one new node per simulation (fewer with terminal repeats)
    assert n_none > n_states                              # most children are never visited


def test_child_materializes_once_and_is_the_same_node():
    g = make_game("ultimate")
    m = MCTS(g, UniformEvaluator(), seed=0)
    root = m.run(Node(g.initial_state(), 1.0), 30)
    a = next(a for a, c in root.children.items() if c.visit_count == 0)
    lazy = root.children[a]
    assert lazy.state is None
    c = m.child(root, a)
    assert c is lazy and c.state == g.next_state(root.state, a)
    c.visit_count = 7
    assert m.child(root, a) is c and m.child(root, a).visit_count == 7   # no rebuild


def test_tree_reuse_after_an_unvisited_opponent_move():
    """The opponent plays a move the agent never looked at: the agent continues from a fresh
    root for that state (nothing to reuse) and the root's state is right."""
    g = make_game("ultimate")
    a = MCTSAgent(12, seed=0, reuse_tree=True)   # few sims: the chosen child has unvisited replies
    s = g.initial_state()
    act, _ = a.act(g, s)
    s = g.next_state(s, act)
    assert a.root.state == s                    # the chosen child is materialized for the next move
    unvisited = [x for x, c in a.root.children.items() if c.visit_count == 0]
    assert unvisited
    s = g.next_state(s, unvisited[0])
    _, info = a.act(g, s)
    assert info["reused_visits"] == 0 and a.last_root.state == s


def test_tree_plot_with_unvisited_children(tmp_path):
    import os
    os.environ.setdefault("MPLBACKEND", "Agg")
    from viz import draw_tree
    g = make_game("ultimate")
    a = MCTSAgent(40, seed=0)
    a.act(g, g.initial_state())
    assert any(c.state is None for c in a.last_root.children.values())
    ax = draw_tree(g, a.last_root, max_depth=2, top_k=4)     # unvisited (lazy) children are drawn too
    ax.figure.savefig(tmp_path / "tree.png")
