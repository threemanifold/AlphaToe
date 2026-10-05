"""
Live bandit window.

    from bandits import Bandit, UCB1
    from bandits.pygame_ui import BanditWindow
    BanditWindow(Bandit.random(10, seed=0), UCB1()).run()

Each arm is a column: blue dot = policy's estimate, orange whisker = its upper
bound / exploration bonus (UCB) or 2-sigma posterior (Thompson), green bar at
the bottom = selection probability, black dash = true mean (toggle with T),
star = optimal arm. The bottom strip plots cumulative regret and average reward.

Controls: click an arm to pull it yourself, SPACE step the policy once,
P auto-play on/off, +/- speed, T show/hide true means, R reset the same bandit,
N new random bandit, ESC quit.
"""
from __future__ import annotations

import time

import numpy as np
import pygame

from .env import Bandit
from .policies import BanditPolicy

BG = (250, 250, 247)
PANEL = (236, 236, 232)
TEXT = (30, 30, 30)
MUTED = (120, 120, 120)
EST = (31, 111, 178)
BOUND = (233, 162, 59)
PROB = (42, 157, 143)
TRUTH = (20, 20, 20)
LAST = (209, 73, 91)
GRID = (210, 210, 205)


class BanditWindow:
    def __init__(self, bandit: Bandit, policy: BanditPolicy | None = None, steps_per_sec: float = 4.0,
                 autoplay: bool = True, show_truth: bool = True, width: int = 1000, height: int = 640):
        pygame.init()
        self.bandit = bandit
        self.policy = policy
        self.delay = 1.0 / steps_per_sec if steps_per_sec > 0 else 0.0
        self.autoplay = autoplay and policy is not None
        self.show_truth = show_truth
        self.panel_w = 270
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(f"{bandit.k}-armed bandit ({bandit.kind})" + (f" -- {policy.name}" if policy else ""))
        self.font = pygame.font.SysFont("menlo,monaco,couriernew,monospace", 14)
        self.small = pygame.font.SysFont("menlo,monaco,couriernew,monospace", 11)
        self.big = pygame.font.SysFont("helveticaneue,helvetica,arial", 22, bold=True)
        self.clock = pygame.time.Clock()
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self):
        self.bandit.reset()
        if self.policy is not None:
            self.policy.reset(self.bandit.k)
        self.t = 0
        self.arms: list[int] = []
        self.rewards: list[float] = []
        self.regret: list[float] = []
        self.optimal: list[bool] = []
        self.counts = np.zeros(self.bandit.k, dtype=int)
        self.human_q = np.zeros(self.bandit.k)
        self.last_arm: int | None = None
        self.last_reward: float | None = None
        self.last_time = time.time()
        self.stats = self.policy.stats() if self.policy is not None else None

    def new_bandit(self):
        seed = None if self.bandit.seed is None else self.bandit.seed + 1000
        self.bandit = Bandit.random(self.bandit.k, self.bandit.kind, seed=seed, std=self.bandit.std, drift=self.bandit.drift)
        self.reset()

    def pull(self, arm: int, by_policy: bool):
        means = self.bandit.means
        r = self.bandit.pull(arm)
        if by_policy and self.policy is not None:
            self.policy.update(arm, r)
            self.stats = self.policy.stats()
        self.counts[arm] += 1
        self.human_q[arm] += (r - self.human_q[arm]) / self.counts[arm]
        self.t += 1
        self.arms.append(arm)
        self.rewards.append(r)
        self.optimal.append(bool(means[arm] == means.max()))
        self.regret.append((self.regret[-1] if self.regret else 0.0) + float(means.max() - means[arm]))
        self.last_arm, self.last_reward = arm, r
        self.last_time = time.time()

    def step_policy(self):
        if self.policy is None:
            return
        self.pull(self.policy.select(), by_policy=True)

    # -------------------------------------------------------------- geometry
    @property
    def plot_rect(self) -> pygame.Rect:
        w, h = self.screen.get_size()
        return pygame.Rect(50, 40, w - self.panel_w - 80, int(h * 0.58))

    @property
    def curve_rect(self) -> pygame.Rect:
        w, h = self.screen.get_size()
        top = self.plot_rect.bottom + 60
        return pygame.Rect(50, top, w - self.panel_w - 80, h - top - 30)

    def _arm_x(self, i: int) -> int:
        pr = self.plot_rect
        return pr.left + int((i + 0.5) * pr.width / self.bandit.k)

    def _y(self, v: float) -> int:
        lo, hi = self.bandit.reward_range()
        pr = self.plot_rect
        v = min(max(v, lo), hi)
        return pr.bottom - int((v - lo) / (hi - lo) * pr.height)

    def _arm_at(self, pos) -> int | None:
        pr = self.plot_rect
        if pr.inflate(0, 60).collidepoint(pos):
            i = int((pos[0] - pr.left) / pr.width * self.bandit.k)
            if 0 <= i < self.bandit.k:
                return i
        return None

    # --------------------------------------------------------------- drawing
    def _text(self, s, pos, font=None, color=TEXT, center=False):
        surf = (font or self.font).render(s, True, color)
        rect = surf.get_rect(center=pos) if center else surf.get_rect(topleft=pos)
        self.screen.blit(surf, rect)

    def _draw_arms(self):
        pr = self.plot_rect
        lo, hi = self.bandit.reward_range()
        pygame.draw.rect(self.screen, (255, 255, 255), pr)
        # horizontal grid + axis labels
        for v in np.linspace(lo, hi, 5):
            y = self._y(v)
            pygame.draw.line(self.screen, GRID, (pr.left, y), (pr.right, y))
            self._text(f"{v:+.1f}", (4, y - 7), self.small, MUTED)
        if lo < 0 < hi:
            pygame.draw.line(self.screen, (160, 160, 160), (pr.left, self._y(0)), (pr.right, self._y(0)), 1)
        pygame.draw.rect(self.screen, (120, 120, 120), pr, 1)

        stats = self.stats if self.policy is not None else {"estimates": self.human_q, "counts": self.counts}
        est, counts = stats["estimates"], stats["counts"]
        colw = pr.width / self.bandit.k
        for i in range(self.bandit.k):
            x = self._arm_x(i)
            if i == self.last_arm:
                hl = pygame.Rect(int(x - colw / 2) + 1, pr.top + 1, int(colw) - 2, pr.height - 2)
                s = pygame.Surface(hl.size, pygame.SRCALPHA)
                s.fill((209, 73, 91, 28))
                self.screen.blit(s, hl.topleft)
            # selection probability bar
            if "probs" in stats:
                ph = int(stats["probs"][i] * pr.height * 0.3)
                bar = pygame.Rect(int(x - colw * 0.3), pr.bottom - ph, int(colw * 0.6), ph)
                s = pygame.Surface(bar.size, pygame.SRCALPHA)
                s.fill((*PROB, 90))
                self.screen.blit(s, bar.topleft)
            # bound whisker
            if "upper" in stats:
                up = stats["upper"][i]
                up_y = pr.top if not np.isfinite(up) else self._y(up)
                low_y = self._y(stats["lower"][i]) if "lower" in stats else self._y(est[i])
                pygame.draw.line(self.screen, BOUND, (x, up_y), (x, low_y), 6)
                if not np.isfinite(up):
                    self._text("inf", (x, pr.top - 10), self.small, BOUND, center=True)
            # thompson sample
            if "samples" in stats and counts.sum() > 0:
                sy = self._y(stats["samples"][i])
                pygame.draw.line(self.screen, (150, 90, 200), (x - 8, sy), (x + 8, sy), 2)
            # estimate
            if counts[i] > 0 or self.policy is not None:
                pygame.draw.circle(self.screen, EST, (x, self._y(est[i])), 6)
            # truth
            if self.show_truth:
                ty = self._y(self.bandit.means[i])
                pygame.draw.line(self.screen, TRUTH, (x - 14, ty), (x + 14, ty), 3)
                if i == self.bandit.optimal_arm:
                    self._text("*", (x + 20, ty - 10), self.big, TRUTH)
            # labels
            self._text(str(i), (x, pr.bottom + 12), self.font, TEXT, center=True)
            self._text(f"n={counts[i]}", (x, pr.bottom + 30), self.small, MUTED, center=True)
            if i == self.last_arm and self.last_reward is not None:
                self._text(f"r={self.last_reward:+.2f}", (x, pr.top - 24), self.font, LAST, center=True)
        self._text("arm", (pr.centerx, pr.bottom + 48), self.small, MUTED, center=True)

    def _draw_curves(self):
        cr = self.curve_rect
        pygame.draw.rect(self.screen, (255, 255, 255), cr)
        pygame.draw.rect(self.screen, (120, 120, 120), cr, 1)
        if self.t < 2:
            self._text("regret (red) and average reward (blue) over time", cr.center, self.small, MUTED, center=True)
            return
        n = self.t
        xs = cr.left + np.arange(n) * (cr.width - 1) / max(n - 1, 1)

        def poly(vals, color, lo, hi):
            vals = np.asarray(vals, dtype=float)
            span = hi - lo if hi > lo else 1.0
            ys = cr.bottom - 1 - (vals - lo) / span * (cr.height - 2)
            if n >= 2:
                pygame.draw.lines(self.screen, color, False, list(zip(xs, ys)), 2)

        reg = np.asarray(self.regret)
        poly(reg, LAST, 0.0, max(reg.max(), 1e-9))
        avg = np.cumsum(self.rewards) / np.arange(1, n + 1)
        lo, hi = self.bandit.reward_range()
        poly(avg, EST, lo, hi)
        self._text(f"regret {reg[-1]:.1f}", (cr.left + 6, cr.top + 4), self.small, LAST)
        self._text(f"avg reward {avg[-1]:+.3f}  (optimal {self.bandit.optimal_mean:+.3f})", (cr.left + 6, cr.top + 18), self.small, EST)

    def _draw_panel(self):
        w, h = self.screen.get_size()
        x0 = w - self.panel_w + 16
        pygame.draw.rect(self.screen, PANEL, pygame.Rect(w - self.panel_w, 0, self.panel_w, h))
        y = 24

        def line(s, font=None, color=TEXT, dy=22):
            nonlocal y
            self._text(s, (x0, y), font, color)
            y += dy

        line(f"{self.bandit.k}-armed bandit", self.big, dy=30)
        line(f"{self.bandit.kind}" + (f", drift {self.bandit.drift}" if self.bandit.drift else ""), color=MUTED)
        line(f"policy: {self.policy.name if self.policy else 'you (click arms)'}", dy=28)
        line(f"step {self.t}")
        if self.t:
            line(f"total reward {sum(self.rewards):+.2f}")
            line(f"% optimal {100 * np.mean(self.optimal):.0f}%")
            line(f"regret {self.regret[-1]:.2f}")
        y += 8
        if self.policy is not None and self.stats is not None:
            best = int(np.argmax(self.stats["estimates"]))
            line(f"policy's best arm: {best}" + (" (correct)" if best == self.bandit.optimal_arm else ""), color=MUTED, dy=18)
        y += 8
        line(f"mode: {'auto' if self.autoplay else 'paused'}  {1 / self.delay if self.delay else 'max'} steps/s"
             if self.policy else "mode: manual", self.small, MUTED, dy=16)
        line(f"truth: {'shown' if self.show_truth else 'hidden'}", self.small, MUTED, dy=20)
        for s in ["click  pull an arm", "SPACE  step policy", "P  auto-play on/off", "+/-  speed",
                  "T  show/hide true means", "R  reset", "N  new random bandit", "ESC  quit"]:
            line(s, self.small, MUTED, dy=15)
        y += 10
        line("legend", self.small, MUTED, dy=15)
        pygame.draw.circle(self.screen, EST, (x0 + 6, y + 6), 5); line("   estimate", self.small, dy=15)
        pygame.draw.line(self.screen, BOUND, (x0 + 6, y), (x0 + 6, y + 12), 6); line("   bound / bonus", self.small, dy=15)
        pygame.draw.rect(self.screen, PROB, pygame.Rect(x0, y + 2, 12, 9)); line("   P(select)", self.small, dy=15)
        pygame.draw.line(self.screen, TRUTH, (x0, y + 6), (x0 + 12, y + 6), 3); line("   true mean  (* optimal)", self.small, dy=15)
        if isinstance(self.stats, dict) and "samples" in self.stats:
            pygame.draw.line(self.screen, (150, 90, 200), (x0, y + 6), (x0 + 12, y + 6), 2); line("   posterior sample", self.small, dy=15)

    def draw(self):
        self.screen.fill(BG)
        self._draw_arms()
        self._draw_curves()
        self._draw_panel()

    # ------------------------------------------------------------------ loop
    def handle_event(self, ev) -> bool:
        if ev.type == pygame.QUIT:
            return False
        if ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                return False
            if ev.key == pygame.K_SPACE:
                self.step_policy()
            elif ev.key == pygame.K_p and self.policy is not None:
                self.autoplay = not self.autoplay
            elif ev.key == pygame.K_t:
                self.show_truth = not self.show_truth
            elif ev.key == pygame.K_r:
                self.reset()
            elif ev.key == pygame.K_n:
                self.new_bandit()
            elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.delay = 0.0 if self.delay < 0.02 else self.delay / 2
            elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.delay = 0.02 if self.delay == 0 else min(2.0, self.delay * 2)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            arm = self._arm_at(ev.pos)
            if arm is not None:
                # a human pull also teaches the policy, so you can "steer" it
                self.pull(arm, by_policy=True)
        return True

    def run(self, max_steps: int | None = None):
        running = True
        while running:
            for ev in pygame.event.get():
                running = self.handle_event(ev) and running
            if self.autoplay and (max_steps is None or self.t < max_steps):
                if self.delay == 0:
                    for _ in range(50):
                        self.step_policy()
                elif time.time() - self.last_time >= self.delay:
                    self.step_policy()
            self.draw()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()

    def screenshot(self, path: str):
        self.draw()
        pygame.image.save(self.screen, path)
