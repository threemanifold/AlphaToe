"""Headless smoke tests for both renderers (SDL dummy driver / Agg backend)."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pygame
import pytest

from agents import HumanAgent, RandomAgent, play_game
from games import make_game
from viz import draw_history, draw_state, geometry_for
from viz.pygame_ui import GameWindow


@pytest.mark.parametrize("name", ["connect2", "tictactoe", "ultimate", "othello"])
def test_geometry_round_trip(name):
    g = make_game(name)
    geo = geometry_for(g)
    for a in range(g.action_size):
        if a == geo.pass_action:
            assert geo.rc_of(a) is None
            continue
        r, c = geo.rc_of(a)
        assert 0 <= r < geo.rows and 0 <= c < geo.cols
        assert geo.action_at(r, c) == a


@pytest.mark.parametrize("name", ["connect2", "tictactoe", "ultimate", "othello"])
def test_matplotlib_renders(name, tmp_path):
    g = make_game(name)
    outcome, hist = play_game(g, {1: RandomAgent(0), -1: RandomAgent(1)})
    final = g.play(g.initial_state(), [a for _, a, _ in hist])
    fig = draw_history(g, hist[:4], final_state=final)
    fig.savefig(tmp_path / "strip.png")
    ax = draw_state(g, final, policy=np.ones(g.action_size) / g.action_size, value=0.1)
    ax.figure.savefig(tmp_path / "state.png")
    assert (tmp_path / "strip.png").stat().st_size > 0


@pytest.mark.parametrize("name", ["connect2", "tictactoe", "ultimate", "othello"])
def test_pygame_window_plays_and_undoes(name, tmp_path):
    g = make_game(name)
    win = GameWindow(g, {1: HumanAgent(), -1: RandomAgent(0)})
    try:
        # human (X) clicks the first legal cell
        a = g.legal_actions(win.state)[0]
        r, c = win.geo.rc_of(a)
        pos = win._cell_rect(r, c).center
        assert win.human_to_move()
        win._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        assert len(win.history) == 1 and win.state.player == -1
        # it is O's (agent's) turn now: clicks are ignored
        win._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        assert len(win.history) == 1
        # agent step for O
        win.agent_step()
        assert len(win.history) == 2 and "policy" in win.history[-1][2]
        # human clicking an occupied cell is rejected with a message
        if not win.state.is_terminal:
            win._handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
            assert len(win.history) == 2 and win.message == "illegal move"
        win.screenshot(str(tmp_path / "shot.png"))
        # undo / redo
        win.undo(); win.undo()
        assert win.state == g.initial_state()
        win.redo()
        assert len(win.history) == 1
        # reset and quit event
        win._handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r))
        assert win.history == []
        assert win._handle_event(pygame.event.Event(pygame.QUIT)) is False
        # show() for externally driven states
        assert win.show(g.initial_state(), {"value": 0.0}) is True
    finally:
        pygame.quit()
