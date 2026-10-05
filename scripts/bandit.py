"""
Multi-armed bandit playground.

    uv run bandit                                  # watch UCB1 on a 10-armed Gaussian bandit
    uv run bandit --policy thompson --kind bernoulli
    uv run bandit --policy human                   # pull arms yourself (truth hidden: press T)
    uv run bandit --policy eps --epsilon 0.1 --drift 0.01 --step-size 0.1
    uv run bandit --ui mpl --steps 1000 --runs 200 # compare all policies (Sutton & Barto fig 2.2 style)
    uv run bandit --ui mpl --policy ucb --runs 1   # one run: learning curves + final arm view

Policies: random, greedy, optimistic, eps, ucb, thompson, gradient, human.
"""
from __future__ import annotations

import argparse
import math

from bandits import Bandit, compare, make_policy, run
from bandits.policies import POLICIES


def build_policy(name, args, seed):
    kw = {}
    if args.step_size is not None and name in ("greedy", "eps", "ucb", "random"):
        kw["step_size"] = args.step_size
    if name == "eps":
        kw["epsilon"] = args.epsilon
    if name == "ucb":
        kw["c"] = args.c
    if name == "thompson":
        kw.update(kind=args.kind, obs_std=args.std)
    if name == "optimistic":
        kw["init"] = args.init if args.init is not None else (1.0 if args.kind == "bernoulli" else 5.0)
    return make_policy(name, seed=seed, **kw)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="ucb", choices=sorted(POLICIES) + ["human", "all"])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--kind", default="gaussian", choices=["gaussian", "bernoulli"])
    p.add_argument("--std", type=float, default=1.0, help="gaussian reward noise")
    p.add_argument("--drift", type=float, default=0.0, help="random-walk std of the means per step (non-stationary)")
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--c", type=float, default=math.sqrt(2))
    p.add_argument("--init", type=float, default=None, help="optimistic initial value")
    p.add_argument("--step-size", type=float, default=None, help="constant step size instead of sample averages")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--runs", type=int, default=200, help="mpl: bandits to average over")
    p.add_argument("--speed", type=float, default=4.0, help="pygame: steps per second")
    p.add_argument("--hide-truth", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ui", default="pygame", choices=["pygame", "mpl"])
    p.add_argument("--out", default=None, help="mpl: save figure(s) with this prefix")
    args = p.parse_args(argv)

    env_kw = dict(kind=args.kind, std=args.std, drift=args.drift)

    if args.ui == "pygame":
        from bandits.pygame_ui import BanditWindow
        bandit = Bandit.random(args.k, seed=args.seed, **env_kw)
        policy = None if args.policy in ("human", "all") else build_policy(args.policy, args, args.seed)
        BanditWindow(bandit, policy, steps_per_sec=args.speed, show_truth=not args.hide_truth).run()
        return

    import matplotlib.pyplot as plt
    from bandits.viz_mpl import plot_arms, plot_comparison

    names = [n for n in POLICIES] if args.policy in ("all", "human") else [args.policy]
    if args.runs > 1 or len(names) > 1:
        curves = compare(lambda i: Bandit.random(args.k, seed=args.seed + i, **env_kw),
                         {n: (lambda i, n=n: build_policy(n, args, args.seed + 7919 * i)) for n in names},
                         steps=args.steps, runs=args.runs)
        fig = plot_comparison(curves, title=f"{args.k}-armed {args.kind} bandit, {args.runs} runs")
        if args.out:
            fig.savefig(f"{args.out}_curves.png", dpi=130)
    if len(names) == 1:
        bandit = Bandit.random(args.k, seed=args.seed, **env_kw)
        policy = build_policy(names[0], args, args.seed)
        res = run(bandit, policy, args.steps)
        ax = plot_arms(bandit, policy.stats(), title=f"{policy.name} after {args.steps} steps, regret {res.regret[-1]:.1f}")
        if args.out:
            ax.figure.savefig(f"{args.out}_arms.png", dpi=130)
    if args.out:
        print("saved", args.out + "_*.png")
    else:
        plt.show()


if __name__ == "__main__":
    main()
