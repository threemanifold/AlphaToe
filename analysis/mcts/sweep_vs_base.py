"""
Sweep MCTS configurations (simulation budget x rollouts per leaf) against a fixed
base MCTS agent and plot the win rate.

    uv run python -m analysis.mcts.sweep_vs_base
    uv run python -m analysis.mcts.sweep_vs_base --game tictactoe --base-sims 450 --base-rollouts 1 \
        --sims 150 300 450 600 --rollouts 1 3 6 10 --games 10
    uv run python -m analysis.mcts.sweep_vs_base --opponent random --sims 10 30 100 300 --rollouts 1 \
        --metric win nonloss --games 50                     # benchmark budgets against a random player

Every configuration plays ``--games`` games against the opponent (``--opponent mcts``:
the base MCTS agent, ``--opponent random``: uniformly random moves), alternating
colours (even games as X). Each game is one task on a bounded process pool
(``--workers``, default: all cores). Points sharing a simulation budget share a
colour; ``--metric`` may list several metrics, one panel each. Results (wins / draws /
losses per config) are saved next to the plot as JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from agents import MCTSAgent, RandomAgent, play_game
from games import make_game

PLOTS = (Path(os.environ["AZ_OUT_DIR"]) / Path(__file__).resolve().parent.relative_to(Path(__file__).resolve().parents[2]) / "plots"
         if os.environ.get("AZ_OUT_DIR") else Path(__file__).parent / "plots")


def make_opponent(base, seed):
    """``base`` is (sims, rollouts) for an MCTS opponent or the string "random"."""
    return RandomAgent(seed=seed) if base == "random" else MCTSAgent(base[0], n_rollouts=base[1], seed=seed)


def opponent_name(base) -> str:
    return "random" if base == "random" else f"base MCTS ({base[0]} sims, {base[1]} rollout(s))"


def play_one(game_name: str, cfg: tuple[int, int], base, game_index: int, seed: int) -> int:
    """Play one game of cfg vs the opponent. Even game indices: cfg is X. Returns the
    outcome from cfg's perspective (+1 win, 0 draw, -1 loss)."""
    game = make_game(game_name)
    a = MCTSAgent(cfg[0], n_rollouts=cfg[1], seed=seed)
    b = make_opponent(base, seed + 1)
    if game_index % 2 == 0:
        outcome, _ = play_game(game, {1: a, -1: b})
        return int(outcome)
    outcome, _ = play_game(game, {1: b, -1: a})
    return int(-outcome)


def run_sweep(game_name, base, sims_list, rollouts_list, games, seed, workers):
    """One task per game, scheduled onto a bounded process pool, heaviest first.

    Every game is a pure function of (config, game index, seed), so tasks need no
    shared state and the result is reproducible regardless of scheduling order."""
    configs = [(s, r) for s in sims_list for r in rollouts_list]
    tasks = [(cfg, i) for cfg in configs for i in range(games)]
    tasks.sort(key=lambda t: -t[0][0] * t[0][1])  # long games first -> better packing at the end
    tally = {cfg: {"wins": 0, "draws": 0, "losses": 0} for cfg in configs}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers or int(os.environ.get("AZ_WORKERS") or 0) or None) as ex:
        futures = {}
        for cfg, i in tasks:
            cfg_index = configs.index(cfg)
            game_seed = seed * 1_000_003 + cfg_index * 10_007 + i * 2
            futures[ex.submit(play_one, game_name, cfg, base, i, game_seed)] = cfg
        for fut in as_completed(futures):
            cfg = futures[fut]
            outcome = fut.result()
            tally[cfg]["wins" if outcome == 1 else "draws" if outcome == 0 else "losses"] += 1
            done += 1
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                print(f"\r  {done}/{len(tasks)} games, {time.time() - t0:.0f}s", end="", flush=True)
    print(f"\r{len(configs)} configs x {games} games in {time.time() - t0:.1f}s "
          f"({len(tasks)} games on {workers or 'all'} workers)")
    return [{"sims": cfg[0], "rollouts": cfg[1], "games": games, **tally[cfg]} for cfg in configs]


METRICS = {  # name -> (value from a tally row, axis label)
    "win": (lambda r: r["wins"] / r["games"], "win rate"),
    "draw": (lambda r: r["draws"] / r["games"], "draw rate"),
    "loss": (lambda r: r["losses"] / r["games"], "loss rate"),
    "score": (lambda r: (r["wins"] + 0.5 * r["draws"]) / r["games"], "score  (win + draw/2)"),
    "nonloss": (lambda r: (r["wins"] + r["draws"]) / r["games"], "win + draw rate"),
}


def _metric(r, metric):
    return METRICS[metric][0](r)


def plot(results, game_name, base, games, metrics, out_png):
    """One panel per metric; x = rollouts, colour = simulation budget."""
    import matplotlib.pyplot as plt

    if isinstance(metrics, str):
        metrics = [metrics]
    sims_list = sorted({r["sims"] for r in results})
    rollouts_list = sorted({r["rollouts"] for r in results})
    cmap = plt.get_cmap("viridis")
    colors = {s: cmap(i / max(len(sims_list) - 1, 1)) for i, s in enumerate(sims_list)}
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.5 * len(metrics) + 1.5, 5), squeeze=False)
    x_pos = {r: i for i, r in enumerate(rollouts_list)}
    for ax, metric in zip(axes[0], metrics):
        for s in sims_list:
            rows = sorted([r for r in results if r["sims"] == s], key=lambda r: r["rollouts"])
            xs = np.array([x_pos[r["rollouts"]] for r in rows], dtype=float)
            ys = np.array([_metric(r, metric) for r in rows])
            # binomial standard error as a reminder that n is small
            err = np.sqrt(np.clip(ys * (1 - ys), 0, None) / games)
            jitter = (sims_list.index(s) - (len(sims_list) - 1) / 2) * 0.06
            ax.errorbar(xs + jitter, ys, yerr=err, color=colors[s], fmt="o-", lw=1.2, ms=8, capsize=3,
                        alpha=0.9, label=f"{s} sims")
        ax.set_xticks(range(len(rollouts_list)))
        ax.set_xticklabels([str(r) for r in rollouts_list])
        ax.set_xlabel("rollouts per leaf evaluation")
        ax.set_ylabel(f"{METRICS[metric][1]} vs {opponent_name(base).split(' (')[0]}")
        ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.5, color="#999", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
        ax.legend(title="agent budget", fontsize=9)
    fig.suptitle(f"{game_name}: MCTS configs vs {opponent_name(base)}, {games} games each", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", default="tictactoe")
    p.add_argument("--opponent", default="mcts", choices=["mcts", "random"],
                   help="mcts: the base MCTS agent below; random: uniformly random moves")
    p.add_argument("--base-sims", type=int, default=450, help="(--opponent mcts) base agent simulations")
    p.add_argument("--base-rollouts", type=int, default=1, help="(--opponent mcts) base agent rollouts per leaf")
    p.add_argument("--sims", type=int, nargs="+", default=[150, 300, 450, 600])
    p.add_argument("--rollouts", type=int, nargs="+", default=[1, 3, 6, 10])
    p.add_argument("--games", type=int, default=10, help="games per config vs base (sides alternate)")
    p.add_argument("--metric", nargs="+", default=["win"], choices=sorted(METRICS),
                   help="one panel per metric; nonloss = win + draw rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="processes (default: AZ_WORKERS or all cores)")
    p.add_argument("--name", default=None, help="output file stem (default derived from args)")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    base = "random" if args.opponent == "random" else (args.base_sims, args.base_rollouts)
    PLOTS.mkdir(parents=True, exist_ok=True)
    base_tag = "random" if base == "random" else f"base{base[0]}x{base[1]}"
    stem = args.name or f"sweep_{args.game}_{base_tag}_g{args.games}"
    results = run_sweep(args.game, base, args.sims, args.rollouts, args.games, args.seed, args.workers)

    (PLOTS / f"{stem}.json").write_text(json.dumps(
        {"game": args.game, "opponent": opponent_name(base), "games": args.games,
         "seed": args.seed, "results": results}, indent=1))
    for r in sorted(results, key=lambda r: (r["sims"], r["rollouts"])):
        print(f"  {r['sims']:>4} sims x {r['rollouts']:>2} rollouts:  W {r['wins']:>2}  D {r['draws']:>2}  L {r['losses']:>2}")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    fig = plot(results, args.game, base, args.games, args.metric, PLOTS / f"{stem}.png")
    print("saved", PLOTS / f"{stem}.png", "and .json")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
