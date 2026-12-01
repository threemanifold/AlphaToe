"""
Interactive pygame window for every game.

Usage (interactive, human vs agent)::

    from viz.pygame_ui import GameWindow
    GameWindow(game, {1: HumanAgent(), -1: RandomAgent()}).run()

Usage (watch an algorithm from your own loop, e.g. during training)::

    win = GameWindow(game)
    for state, info in my_self_play_generator():
        if not win.show(state, info):      # returns False if the user closed the window
            break

Controls
--------
* click            play a move (when a human is to move)
* S                pass, in games that have one (only when passing is the only legal move;
                   a click anywhere on the board does the same then)
* SPACE            step: let the agent to move play one move (paused mode)
* P                toggle auto-play (agents move on their own with a delay)
* U / LEFT         undo one move / step back in replay
* RIGHT            step forward in replay (after undo)
* R                reset the game
* H                toggle policy / value overlay
* +  /  -          faster / slower auto-play
* ESC / close      quit

Everything the agents put in ``info`` (see ``agents``) is drawn:
``policy`` as a heat-map with numbers, ``value`` as a bar, ``q`` as per-cell text.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pygame

from agents import Agent, HumanAgent
from games import Game
from games.base import State, symbol
from games.ultimate_tictactoe import FULL
from .geometry import geometry_for

BG = (250, 250, 247)
GRID = (40, 40, 40)
X_COLOR = (209, 73, 91)
O_COLOR = (31, 111, 178)
HILITE = (255, 243, 176)
LAST = (42, 157, 143)
PANEL = (236, 236, 232)
TEXT = (30, 30, 30)
MUTED = (120, 120, 120)


def _heat(t: float) -> tuple[int, int, int]:
    """0..1 -> pale yellow .. deep red."""
    t = max(0.0, min(1.0, t))
    r = 255
    g = int(240 - 170 * t)
    b = int(150 - 150 * t)
    return (r, g, b)


class GameWindow:
    def __init__(self, game: Game, agents: dict[int, Agent] | None = None,
                 cell_px: int | None = None, panel_px: int = 260, move_delay: float = 0.6,
                 autoplay: bool = True, show_overlay: bool = True, title: str | None = None):
        self.game = game
        self.geo = geometry_for(game)
        self.agents = agents or {}
        self.move_delay = move_delay
        self.autoplay = autoplay
        self.show_overlay = show_overlay

        R, C = self.geo.rows, self.geo.cols
        if cell_px is None:
            cell_px = max(56, min(140, 560 // max(R, C)))
        self.cell = cell_px
        self.margin = 24
        self.board_w = C * cell_px
        self.board_h = R * cell_px
        self.panel_w = panel_px
        w = self.board_w + 2 * self.margin + panel_px
        h = max(self.board_h + 2 * self.margin, 420)

        pygame.init()
        pygame.display.set_caption(title or f"{type(game).__name__}")
        self.screen = pygame.display.set_mode((w, h))
        self.font = pygame.font.SysFont("menlo,monaco,couriernew,monospace", 15)
        self.small = pygame.font.SysFont("menlo,monaco,couriernew,monospace", 11)
        self.big = pygame.font.SysFont("helveticaneue,helvetica,arial", 22, bold=True)
        self.clock = pygame.time.Clock()

        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.state: State = self.game.initial_state()
        self.history: list[tuple[State, int, dict[str, Any]]] = []  # (state_before, action, info)
        self.future: list[tuple[State, int, dict[str, Any]]] = []   # undone moves, for redo
        self.info: dict[str, Any] = {}
        self.last_action: int | None = None
        self.last_move_time = time.time()
        self.message = ""
        for ag in self.agents.values():
            ag.reset()

    def _apply(self, action: int, info: dict[str, Any]):
        self.history.append((self.state, action, info))
        self.future.clear()
        self.state = self.game.next_state(self.state, action)
        self.last_action = action
        self.info = info  # keep the mover's analysis on screen until the next move
        self.last_move_time = time.time()

    def undo(self):
        if not self.history:
            return
        s, a, info = self.history.pop()
        self.future.append((self.state, a, info))
        self.state = s
        self.info = info
        self.last_action = self.history[-1][1] if self.history else None

    def redo(self):
        if not self.future:
            return
        s, a, info = self.future.pop()
        self.history.append((self.state, a, info))
        self.state = s
        self.info = {}
        self.last_action = a

    def agent_step(self):
        """Ask the agent to move to play one move (if it is not a human)."""
        if self.state.is_terminal:
            return
        ag = self.agents.get(self.state.player)
        if ag is None or isinstance(ag, HumanAgent):
            return
        t0 = time.time()
        if hasattr(ag, "on_progress"):
            last = [0.0]

            def progress(info, i):
                if time.time() - last[0] < 0.03:
                    return
                last[0] = time.time()
                pygame.event.pump()
                self._draw(preview_info={**info, "agent": ag.name, "thinking": f"{i} sims"})
                pygame.display.flip()

            ag.on_progress = progress if self.show_overlay else None
        action, info = ag.act(self.game, self.state)
        self.info = dict(info)
        self.info.setdefault("agent", ag.name)
        self.info["think_s"] = time.time() - t0
        # show the agent's thoughts briefly before the move lands
        self._draw(preview_info=self.info)
        pygame.display.flip()
        self._apply(action, self.info)

    def human_to_move(self) -> bool:
        return (not self.state.is_terminal
                and isinstance(self.agents.get(self.state.player), HumanAgent))

    def must_pass(self) -> bool:
        """The mover has no move but the pass action (Othello)."""
        p = self.geo.pass_action
        return p is not None and not self.state.is_terminal and self.game.legal_actions(self.state) == [p]

    # --------------------------------------------------------------- geometry
    def _cell_rect(self, r: int, c: int) -> pygame.Rect:
        return pygame.Rect(self.margin + c * self.cell, self.margin + r * self.cell, self.cell, self.cell)

    def _cell_at(self, pos) -> tuple[int, int] | None:
        x, y = pos
        c = (x - self.margin) // self.cell
        r = (y - self.margin) // self.cell
        if 0 <= r < self.geo.rows and 0 <= c < self.geo.cols:
            return int(r), int(c)
        return None

    # ---------------------------------------------------------------- drawing
    def _draw_mark(self, surf, rect: pygame.Rect, v: int, width: int, shrink: float = 0.28):
        if self.geo.stone == "disc" and v in (1, -1):
            radius = int(rect.width * 0.4)
            pygame.draw.circle(surf, X_COLOR if v == 1 else O_COLOR, rect.center, radius)
            pygame.draw.circle(surf, GRID, rect.center, radius, 2)
            return
        pad = int(rect.width * shrink)
        if v == 1:
            pygame.draw.line(surf, X_COLOR, (rect.left + pad, rect.top + pad), (rect.right - pad, rect.bottom - pad), width)
            pygame.draw.line(surf, X_COLOR, (rect.left + pad, rect.bottom - pad), (rect.right - pad, rect.top + pad), width)
        elif v == -1:
            pygame.draw.circle(surf, O_COLOR, rect.center, rect.width // 2 - pad, width)

    def _draw_board(self, info: dict[str, Any]):
        s = self.state
        geo = self.geo
        board_rect = pygame.Rect(self.margin, self.margin, self.board_w, self.board_h)
        pygame.draw.rect(self.screen, (255, 255, 255), board_rect)

        # active-region tint (disc games mark their legal cells with a dot on top instead, below)
        if geo.stone != "disc":
            for r, c in geo.highlight_cells(s):
                pygame.draw.rect(self.screen, HILITE, self._cell_rect(r, c))

        # policy heat-map + numbers
        policy = info.get("policy") if self.show_overlay else None
        q = info.get("q") if self.show_overlay else None
        numbered: set[tuple[int, int]] = set()   # cells carrying overlay text
        if policy is not None:
            policy = np.asarray(policy, dtype=float)
            pmax = policy.max() if policy.max() > 0 else 1.0
            for a in np.flatnonzero(policy > 1e-4):
                if geo.rc_of(int(a)) is None:   # pass: shown in the panel
                    continue
                r, c = geo.rc_of(int(a))
                numbered.add((r, c))
                rect = self._cell_rect(r, c)
                t = 0.1 + 0.4 * policy[a] / pmax + 0.4 * policy[a]
                pygame.draw.rect(self.screen, _heat(min(t, 0.9)), rect)
                font = self.font if self.cell >= 60 else self.small
                txt = font.render(f"{policy[a]:.2f}", True, TEXT)
                self.screen.blit(txt, txt.get_rect(center=(rect.centerx, rect.centery - (8 if q is not None else 0))))
                if q is not None and not np.isnan(q[a]):
                    txt = self.small.render(f"q{q[a]:+.2f}", True, TEXT)
                    self.screen.blit(txt, txt.get_rect(center=(rect.centerx, rect.centery + 10)))

        # grid lines
        for i in range(geo.cols + 1):
            x = self.margin + i * self.cell
            w = 4 if i in geo.thick_lines or i in (0, geo.cols) else 1
            pygame.draw.line(self.screen, GRID, (x, self.margin), (x, self.margin + self.board_h), w)
        for i in range(geo.rows + 1):
            y = self.margin + i * self.cell
            w = 4 if i in geo.thick_lines or i in (0, geo.rows) else 1
            pygame.draw.line(self.screen, GRID, (self.margin, y), (self.margin + self.board_w, y), w)

        # stones
        width = max(3, self.cell // 12)
        for r in range(geo.rows):
            for c in range(geo.cols):
                v = geo.cell_value(s, r, c)
                if v:
                    self._draw_mark(self.screen, self._cell_rect(r, c), v, width)

        # legal moves of a disc game: a small dot in the mover's colour, in the corner where overlay text is
        if geo.stone == "disc":
            radius = max(4, self.cell // 10)
            for r, c in geo.highlight_cells(s):
                rect = self._cell_rect(r, c)
                at = (rect.left + 2 * radius, rect.top + 2 * radius) if (r, c) in numbered else rect.center
                pygame.draw.circle(self.screen, X_COLOR if s.player == 1 else O_COLOR, at, radius)

        # last move
        if self.last_action is not None and geo.rc_of(self.last_action) is not None:
            r, c = geo.rc_of(self.last_action)
            pygame.draw.rect(self.screen, LAST, self._cell_rect(r, c).inflate(-4, -4), 3)

        # macro marks (ultimate)
        for r0, c0, size, v in geo.macro_marks(s):
            rect = pygame.Rect(self.margin + c0 * self.cell, self.margin + r0 * self.cell, size * self.cell, size * self.cell)
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            overlay.fill((150, 150, 150, 110) if v == FULL else (255, 255, 255, 170))
            self.screen.blit(overlay, rect.topleft)
            if v != FULL:
                self._draw_mark(self.screen, rect, v, max(6, self.cell // 4), shrink=0.18)

    def _draw_panel(self, info: dict[str, Any]):
        x0 = self.margin * 2 + self.board_w
        panel = pygame.Rect(x0 - self.margin // 2, 0, self.panel_w + self.margin // 2, self.screen.get_height())
        pygame.draw.rect(self.screen, PANEL, panel)
        y = self.margin
        s = self.state

        def line(text, font=None, color=TEXT, dy=22):
            nonlocal y
            txt = (font or self.font).render(text, True, color)
            self.screen.blit(txt, (x0, y))
            y += dy

        line(type(self.game).__name__, self.big, dy=34)
        if s.is_terminal:
            o = s.outcome
            line("Draw" if o == 0 else f"{symbol(o)} wins!", self.big, X_COLOR if o == 1 else O_COLOR if o == -1 else MUTED, dy=34)
        else:
            who = self.agents.get(s.player)
            name = who.name if who else "external"
            line(f"{symbol(s.player)} to move  ({name})", dy=26)
        line(f"move {len(self.history)}" + (f"   active board {s.active}" if hasattr(s, "active") and s.active >= 0 else ""), color=MUTED)
        if self.geo.status(s):
            line(self.geo.status(s), color=MUTED)
        if self.last_action is not None and self.last_action == self.geo.pass_action:
            line(f"{symbol(-s.player)} had no move and passed", color=MUTED)
        if self.human_to_move() and self.must_pass():
            line("no legal move: click or S to pass", color=X_COLOR)
        policy = info.get("policy")
        if policy is not None and self.geo.pass_action is not None and self.show_overlay:
            pp = float(np.asarray(policy)[self.geo.pass_action])
            if pp > 1e-4:
                line(f"pass: {pp:.2f}", color=MUTED)
        y += 6

        # value bar
        v = info.get("value")
        if v is not None and self.show_overlay:
            line(f"{info.get('agent', 'agent')} value: {v:+.3f}", color=MUTED, dy=18)
            bar = pygame.Rect(x0, y, self.panel_w - self.margin, 14)
            pygame.draw.rect(self.screen, (255, 255, 255), bar)
            mid = bar.centerx
            fill_w = int(abs(v) * bar.width / 2)
            fill = pygame.Rect(mid if v >= 0 else mid - fill_w, bar.top, fill_w, bar.height)
            pygame.draw.rect(self.screen, LAST if v >= 0 else X_COLOR, fill)
            pygame.draw.rect(self.screen, GRID, bar, 1)
            pygame.draw.line(self.screen, GRID, (mid, bar.top), (mid, bar.bottom), 1)
            y += 24
        if "think_s" in info:
            line(f"thought for {info['think_s']*1000:.0f} ms", color=MUTED, dy=18)
        for k, val in info.items():
            if k in ("policy", "value", "q", "agent", "think_s", "visits", "priors"):
                continue
            if isinstance(val, (int, float, str)):
                line(f"{k}: {val}", self.small, MUTED, dy=16)
        if self.message:
            line(self.message, color=X_COLOR)
        y += 10

        mode = "auto" if self.autoplay else "paused (SPACE steps)"
        line(f"mode: {mode}  delay {self.move_delay:.1f}s", self.small, MUTED, dy=16)
        line(f"overlay: {'on' if self.show_overlay else 'off'}", self.small, MUTED, dy=20)
        keys = ["click  play"] + (["S  pass (when forced)"] if self.geo.pass_action is not None else [])
        for t in keys + ["SPACE  step agent", "P  auto-play on/off", "U/LEFT undo  RIGHT redo",
                  "R  reset", "H  overlay on/off", "+/-  speed", "ESC  quit"]:
            line(t, self.small, MUTED, dy=15)

        # move list
        y += 8
        moves = [self.game.action_to_str(a) for _, a, _ in self.history]
        if moves:
            text = " ".join(f"{i+1}.{m}" if i % 2 == 0 else m for i, m in enumerate(moves))
            # wrap
            words, row = text.split(" "), ""
            for wd in words:
                if self.small.size(row + " " + wd)[0] > self.panel_w - self.margin:
                    line(row, self.small, TEXT, dy=14)
                    row = wd
                else:
                    row = (row + " " + wd).strip()
            if row:
                line(row, self.small, TEXT, dy=14)

    def _draw(self, preview_info: dict[str, Any] | None = None):
        self.screen.fill(BG)
        info = preview_info if preview_info is not None else self.info
        self._draw_board(info)
        self._draw_panel(info)

    # ------------------------------------------------------------------ loops
    def _handle_event(self, ev) -> bool:
        """Returns False when the window should close."""
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                return False
            if ev.key == pygame.K_r:
                self.reset()
            elif ev.key in (pygame.K_u, pygame.K_LEFT):
                self.undo()
            elif ev.key == pygame.K_RIGHT:
                self.redo()
            elif ev.key == pygame.K_SPACE:
                self.agent_step()
            elif ev.key == pygame.K_s and self.human_to_move() and self.must_pass():
                self._apply(self.geo.pass_action, {"agent": "human"})
                self.message = ""
            elif ev.key == pygame.K_p:
                self.autoplay = not self.autoplay
                self.last_move_time = time.time()
            elif ev.key == pygame.K_h:
                self.show_overlay = not self.show_overlay
            elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.move_delay = max(0.0, self.move_delay / 1.5)
            elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.move_delay = min(5.0, self.move_delay * 1.5 + 0.05)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.human_to_move():
            rc = self._cell_at(ev.pos)
            if rc is not None and self.must_pass():
                self._apply(self.geo.pass_action, {"agent": "human"})
                self.message = ""
            elif rc is not None:
                a = self.geo.action_at(*rc)
                if a in self.game.legal_actions(self.state):
                    self._apply(a, {"agent": "human"})
                    self.message = ""
                else:
                    self.message = "illegal move"
        return True

    def run(self):
        """Blocking interactive loop for human/agent play."""
        running = True
        while running:
            for ev in pygame.event.get():
                running = self._handle_event(ev) and running
            if (self.autoplay and not self.human_to_move() and not self.state.is_terminal
                    and self.agents.get(self.state.player) is not None
                    and time.time() - self.last_move_time >= self.move_delay):
                self.agent_step()
            self._draw()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()

    def show(self, state: State, info: dict[str, Any] | None = None, last_action: int | None = None) -> bool:
        """Non-blocking: display an externally produced state (e.g. from a
        training loop) and process window events. Returns False if the user
        asked to quit."""
        self.state = state
        self.info = info or {}
        self.last_action = last_action
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_h:
                self.show_overlay = not self.show_overlay
        self._draw()
        pygame.display.flip()
        return True

    def replay(self, history, final_state: State | None = None):
        """Step through a recorded game (from ``play_game``) with LEFT/RIGHT.

        ``history`` is a list of ``(state_before, action, info)``; pass the
        terminal state as ``final_state`` to be able to step onto it."""
        self.reset()
        self.agents = {}
        frames = [(s, a, info) for s, a, info in history]
        if final_state is not None:
            frames.append((final_state, None, {}))
        self.state, _, self.info = frames[0]
        # ``future`` holds (state_after, action_that_led_there, info_at_state_after)
        # in reverse order so that ``redo`` pops them front to back.
        self.future = [(frames[i][0], frames[i - 1][1], frames[i][2]) for i in range(len(frames) - 1, 0, -1)]
        self.autoplay = False
        self.run()

    def screenshot(self, path: str):
        self._draw()
        pygame.image.save(self.screen, path)
