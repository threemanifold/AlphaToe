import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pygame
import pytest

from bandits import (Bandit, EpsilonGreedy, Gradient, Greedy, RandomPolicy, ThompsonSampling, UCB1,
                     compare, make_policy, run)
from bandits.policies import POLICIES
from bandits.pygame_ui import BanditWindow
from bandits.viz_mpl import plot_arms, plot_comparison


def test_env_basics():
    b = Bandit.random(5, "bernoulli", seed=0)
    assert b.k == 5 and 0 <= b.means.min() and b.means.max() <= 1
    rs = [b.pull(b.optimal_arm) for _ in range(200)]
    assert set(rs) <= {0.0, 1.0}
    assert abs(np.mean(rs) - b.optimal_mean) < 0.15
    g = Bandit(means=[0.0, 1.0], std=0.1, seed=1)
    assert abs(np.mean([g.pull(1) for _ in range(200)]) - 1.0) < 0.05
    with pytest.raises(IndexError):
        g.pull(2)


def test_drift_changes_means_and_reset_restores():
    b = Bandit(means=[0.0, 0.0], drift=0.5, seed=0)
    for _ in range(20):
        b.pull(0)
    assert not np.allclose(b.means, 0)
    b.reset()
    assert np.allclose(b.means, 0)


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_policy_interface_and_stats(name):
    p = make_policy(name, seed=0)
    p.reset(4)
    for _ in range(50):
        a = p.select()
        assert 0 <= a < 4
        p.update(a, float(np.random.default_rng(a).normal()))
    st = p.stats()
    assert st["estimates"].shape == (4,) and st["counts"].sum() == 50
    if "probs" in st:
        assert np.isclose(st["probs"].sum(), 1.0, atol=1e-6)


def test_ucb1_tries_every_arm_first_then_learns():
    b = Bandit(means=[0.0, 0.0, 0.0, 2.0], std=0.5, seed=0)
    p = UCB1(seed=0)
    res = run(b, p, steps=500)
    assert sorted(res.arms[:4]) == [0, 1, 2, 3]
    assert res.optimal[-200:].mean() > 0.9
    assert res.regret[-1] < 0.3 * 500 * 2  # far below random's expected regret


def test_thompson_bernoulli_finds_best_arm():
    b = Bandit(means=[0.2, 0.5, 0.8], kind="bernoulli", seed=0)
    p = ThompsonSampling(kind="bernoulli", seed=0)
    res = run(b, p, steps=1000)
    assert res.optimal[-300:].mean() > 0.9
    st = p.stats()
    assert np.argmax(st["estimates"]) == 2 and np.argmax(st["probs"]) == 2


def test_smarter_policies_beat_random_on_average():
    curves = compare(lambda i: Bandit.random(10, seed=i),
                     {"random": lambda i: RandomPolicy(seed=i),
                      "eps": lambda i: EpsilonGreedy(0.1, seed=i),
                      "ucb": lambda i: UCB1(seed=i),
                      "gradient": lambda i: Gradient(0.1, seed=i),
                      "optimistic": lambda i: Greedy(init=5.0, step_size=0.1, seed=i)},
                     steps=300, runs=20)
    for name in ("eps", "ucb", "gradient", "optimistic"):
        assert curves[name]["regret"][-1] < 0.5 * curves["random"]["regret"][-1], name
        assert curves[name]["pct_optimal"][-50:].mean() > 0.5, name


def test_mpl_plots(tmp_path):
    b = Bandit.random(6, seed=0)
    p = UCB1(seed=0)
    run(b, p, 100)
    plot_arms(b, p.stats()).figure.savefig(tmp_path / "arms.png")
    curves = compare(lambda i: Bandit.random(4, seed=i), {"ucb": lambda i: UCB1(seed=i)}, steps=50, runs=3)
    plot_comparison(curves).savefig(tmp_path / "curves.png")


def test_pygame_window_steps_and_clicks(tmp_path):
    b = Bandit.random(6, seed=0)
    win = BanditWindow(b, UCB1(seed=0), autoplay=False)
    try:
        win.step_policy()
        assert win.t == 1
        x = win._arm_x(3)
        win.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, win.plot_rect.centery)))
        assert win.t == 2 and win.last_arm == 3 and win.counts[3] == 1
        win.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        assert win.show_truth is False
        for _ in range(30):
            win.step_policy()
        win.screenshot(str(tmp_path / "bandit.png"))
        win.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
        assert win.t == 0
        assert win.handle_event(pygame.event.Event(pygame.QUIT)) is False
        # human-only window
        pygame.quit()
        win = BanditWindow(Bandit.random(3, seed=1), None)
        win.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(win._arm_x(0), win.plot_rect.centery)))
        assert win.t == 1
        win.draw()
    finally:
        pygame.quit()
