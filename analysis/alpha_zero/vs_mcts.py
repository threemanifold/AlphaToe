"""
Trained networks vs pure MCTS or vs a random player: how strong is a checkpoint, with and without search?

    uv run python -m analysis.alpha_zero.vs_mcts --run ttt                          # latest.pt, net + az(50) vs MCTS 50/200/800
    uv run python -m analysis.alpha_zero.vs_mcts --run ttt --iters 1 5 10 30 --mode az --az-sims 25 100
    uv run python -m analysis.alpha_zero.vs_mcts --checkpoints checkpoints/ttt/iter_030.pt --mcts-sims 100 400 1600
    uv run python -m analysis.alpha_zero.vs_mcts --game ultimate --run ult --mcts-sims 200 800 --games 20 --mcts-rollouts 2
    uv run python -m analysis.alpha_zero.vs_mcts --run ttt --iters 1 10 30 --opponent random \
        --az-sims 10 30 100 --metric win nonloss --games 50       # x axis = the agent's own budget

Agents under test: ``net`` = the raw network (argmax of the policy head, no search),
``az`` = network + MCTS with ``--az-sims`` simulations.

* ``--opponent mcts`` (default): pure MCTS with random rollouts (``--mcts-sims`` x
  ``--mcts-rollouts``), one point per opponent budget on the x axis; colour = checkpoint,
  dashed = raw net, solid = net + MCTS.
* ``--opponent random``: uniformly random moves. The x axis is then the agent's own
  budget ("net" first, then each ``--az-sims`` value); colour = checkpoint.

``--metric`` may list several metrics, one panel each (``nonloss`` = win + draw rate).
Every (agent, opponent) pair plays ``--games`` games with alternating colours; each game
is one task on a bounded process pool. Results are saved as JSON next to the plot in
``analysis/alpha_zero/plots/``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PLOTS = (Path(os.environ["AZ_OUT_DIR"]) / Path(__file__).resolve().parent.relative_to(Path(__file__).resolve().parents[2]) / "plots"
         if os.environ.get("AZ_OUT_DIR") else Path(__file__).parent / "plots")
CHECKPOINTS = Path(os.environ.get("AZ_OUT_DIR", Path(__file__).resolve().parents[2])) / "checkpoints"


@dataclass(frozen=True)
class AgentSpec:
    checkpoint: str   # path to .pt
    label: str        # e.g. "iter 30"
    mode: str         # "net" | "az"
    sims: int         # az only (0 for net)

    @property
    def name(self) -> str:
        return f"{self.label} {'net' if self.mode == 'net' else f'az({self.sims})'}"


# ------------------------------------------------------------------ workers
_NETS: dict[str, object] = {}


def _init_worker():
    import torch
    torch.set_num_threads(1)  # one game per process; avoid oversubscribing the cores


def _net(path: str):
    if path not in _NETS:
        from agents import PolicyValueNet
        _NETS[path] = PolicyValueNet.load(path)
    return _NETS[path]


def play_one(game_name: str, spec: AgentSpec, opp, game_index: int, seed: int) -> int:
    """One game of ``spec`` vs ``opp`` = (sims, rollouts) for pure MCTS or "random".
    Even indices: spec is X. Returns the outcome from spec's view (+1 win, 0 draw, -1 loss)."""
    from agents import AlphaZeroAgent, MCTSAgent, NetAgent, RandomAgent, play_game
    from games import make_game
    game = make_game(game_name)
    net = _net(spec.checkpoint)
    a = NetAgent(net, seed=seed) if spec.mode == "net" else AlphaZeroAgent(net, spec.sims, seed=seed)
    b = RandomAgent(seed=seed + 1) if opp == "random" else MCTSAgent(opp[0], n_rollouts=opp[1], seed=seed + 1)
    if game_index % 2 == 0:
        outcome, _ = play_game(game, {1: a, -1: b})
        return int(outcome)
    outcome, _ = play_game(game, {1: b, -1: a})
    return int(-outcome)


def run_matches(game_name, specs, opponents, games, seed, workers):
    pairs = [(s, o) for s in specs for o in opponents]
    tasks = [(pair, i) for pair in pairs for i in range(games)]
    tasks.sort(key=lambda t: -((0 if t[0][1] == "random" else t[0][1][0] * t[0][1][1]) + t[0][0].sims))  # heaviest first
    tally = {pair: {"wins": 0, "draws": 0, "losses": 0} for pair in pairs}
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers or int(os.environ.get("AZ_WORKERS") or 0) or None,
                             initializer=_init_worker) as ex:
        futures = {}
        for pair, i in tasks:
            game_seed = seed * 1_000_003 + pairs.index(pair) * 10_007 + i * 2
            futures[ex.submit(play_one, game_name, pair[0], pair[1], i, game_seed)] = pair
        for fut in as_completed(futures):
            outcome = fut.result()
            tally[futures[fut]]["wins" if outcome == 1 else "draws" if outcome == 0 else "losses"] += 1
            done += 1
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                print(f"\r  {done}/{len(tasks)} games, {time.time() - t0:.0f}s", end="", flush=True)
    print(f"\r{len(specs)} agents x {len(opponents)} opponents x {games} games in {time.time() - t0:.1f}s "
          f"({len(tasks)} games on {workers or 'all'} workers)")
    return [{"agent": asdict(s), "agent_name": s.name,
             "opp_sims": 0 if o == "random" else o[0], "opp_rollouts": 0 if o == "random" else o[1],
             "opponent": "random" if o == "random" else f"mcts({o[0]}x{o[1]})",
             "games": games, **tally[(s, o)]} for s, o in pairs]


# ------------------------------------------------------------------ plot
METRICS = {  # name -> (value from a tally row, axis label)
    "win": (lambda r: r["wins"] / r["games"], "win rate"),
    "draw": (lambda r: r["draws"] / r["games"], "draw rate"),
    "loss": (lambda r: r["losses"] / r["games"], "loss rate"),
    "score": (lambda r: (r["wins"] + 0.5 * r["draws"]) / r["games"], "score  (win + draw/2)"),
    "nonloss": (lambda r: (r["wins"] + r["draws"]) / r["games"], "win + draw rate"),
}


def _metric(r, metric):
    return METRICS[metric][0](r)


def _err(ys, games):
    return np.sqrt(np.clip(ys * (1 - ys), 0, None) / games)   # binomial standard error


def _colors(specs):
    import matplotlib.pyplot as plt
    labels = list(dict.fromkeys(s.label for s in specs))          # checkpoint order as given
    cmap = plt.get_cmap("viridis")
    return {lab: cmap(i / max(len(labels) - 1, 1)) for i, lab in enumerate(labels)}


def plot_vs_mcts(results, specs, game_name, games, metrics, out_png):
    """x = opponent MCTS budget; one line per agent spec (colour = checkpoint, style = mode)."""
    import matplotlib.pyplot as plt

    opp_list = sorted({(r["opp_sims"], r["opp_rollouts"]) for r in results})
    colors = _colors(specs)
    az_sims = sorted({s.sims for s in specs if s.mode == "az"})
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    x_pos = {o: i for i, o in enumerate(opp_list)}
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics) + 1.5, 5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for k, s in enumerate(specs):
            rows = sorted([r for r in results if r["agent_name"] == s.name], key=lambda r: (r["opp_sims"], r["opp_rollouts"]))
            xs = np.array([x_pos[(r["opp_sims"], r["opp_rollouts"])] for r in rows], dtype=float)
            ys = np.array([_metric(r, metric) for r in rows])
            jitter = (k - (len(specs) - 1) / 2) * 0.05
            style = dict(ls="--", marker="x", ms=8) if s.mode == "net" else \
                dict(ls="-", marker=markers[az_sims.index(s.sims) % len(markers)], ms=7)
            ax.errorbar(xs + jitter, ys, yerr=_err(ys, games), color=colors[s.label], lw=1.3, capsize=3,
                        alpha=0.9, label=s.name, **style)
        ax.set_xticks(range(len(opp_list)))
        ax.set_xticklabels([f"{o[0]}" + (f" x{o[1]}" if o[1] != 1 else "") for o in opp_list])
        ax.set_xlabel("opponent: pure MCTS simulations per move (x rollouts per leaf)")
        ax.set_ylabel(f"{METRICS[metric][1]} vs pure MCTS")
        ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.5, color="#999", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="agent (dashed = raw net, solid = net + MCTS)", title_fontsize=8)
    fig.suptitle(f"{game_name}: trained networks vs pure MCTS, {games} games per point", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    return fig


def plot_vs_random(results, specs, game_name, games, metrics, out_png):
    """x = the agent's own budget ("net", then az sims); one line per checkpoint."""
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys(s.label for s in specs))
    colors = _colors(specs)
    budgets = (["net"] if any(s.mode == "net" for s in specs) else []) + sorted({s.sims for s in specs if s.mode == "az"})
    x_pos = {b: i for i, b in enumerate(budgets)}
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics) + 1.5, 5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for k, lab in enumerate(labels):
            rows = [r for r in results if r["agent"]["label"] == lab]
            pts = sorted(((x_pos["net" if r["agent"]["mode"] == "net" else r["agent"]["sims"]], _metric(r, metric))
                          for r in rows), key=lambda t: t[0])
            xs = np.array([t[0] for t in pts], dtype=float)
            ys = np.array([t[1] for t in pts])
            jitter = (k - (len(labels) - 1) / 2) * 0.05
            ax.errorbar(xs + jitter, ys, yerr=_err(ys, games), color=colors[lab], fmt="o-", lw=1.3, ms=7,
                        capsize=3, alpha=0.9, label=lab)
        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_xlabel("agent budget: raw net (no search) or net + MCTS simulations per move")
        ax.set_ylabel(f"{METRICS[metric][1]} vs random")
        ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.5, color="#999", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="checkpoint", title_fontsize=8)
    fig.suptitle(f"{game_name}: trained networks vs a random player, {games} games per point", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    return fig


# ------------------------------------------------------------------ CLI
def resolve_checkpoints(run: str | None, iters: list[int] | None, files: list[str] | None) -> list[tuple[str, str]]:
    """-> [(path, label)]"""
    out = []
    if files:
        for f in files:
            p = Path(f)
            # label = "<run> iter N" / "<run> latest" so checkpoints from different runs stay distinguishable
            tag = "latest" if p.stem == "latest" else p.stem.replace("iter_", "iter ").replace("iter 0", "iter ").replace("iter 0", "iter ")
            out.append((str(p), f"{p.parent.name} {tag}"))
    if run:
        d = Path(run) if Path(run).is_dir() else CHECKPOINTS / run
        if not d.is_dir():
            raise SystemExit(f"run directory not found: {d}")
        if iters:
            out += [(str(d / f"iter_{i:03d}.pt"), f"iter {i}") for i in iters]
        else:
            out.append((str(d / "latest.pt"), f"{d.name} latest"))
    if not out:
        raise SystemExit("give --run (and optionally --iters) or --checkpoints")
    for path, _ in out:
        if not Path(path).exists():
            raise SystemExit(f"checkpoint not found: {path}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", default="tictactoe")
    p.add_argument("--run", default=None, help="run name or directory under checkpoints/")
    p.add_argument("--iters", type=int, nargs="+", default=None, help="with --run: iterations to evaluate (default: latest)")
    p.add_argument("--checkpoints", nargs="+", default=None, help="explicit .pt files (alternative to --run)")
    p.add_argument("--mode", default="both", choices=["net", "az", "both"], help="raw net, net + MCTS, or both")
    p.add_argument("--az-sims", type=int, nargs="+", default=[50], help="simulations per move for the az agent(s)")
    p.add_argument("--opponent", default="mcts", choices=["mcts", "random"],
                   help="mcts: pure rollout MCTS at --mcts-sims budgets (x axis); random: uniformly random moves (x axis = agent budget)")
    p.add_argument("--mcts-sims", type=int, nargs="+", default=[50, 200, 800], help="(--opponent mcts) opponent budgets")
    p.add_argument("--mcts-rollouts", type=int, default=1, help="(--opponent mcts) opponent rollouts per leaf")
    p.add_argument("--games", type=int, default=20, help="games per (agent, opponent) pair, colours alternate")
    p.add_argument("--metric", nargs="+", default=["score"], choices=sorted(METRICS),
                   help="one panel per metric; nonloss = win + draw rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="processes (default: AZ_WORKERS or all cores)")
    p.add_argument("--name", default=None, help="output file stem")
    p.add_argument("--out", default=None, help="write the JSON here instead of plots/<name>.json, and no plot (the arena)")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    ckpts = resolve_checkpoints(args.run, args.iters, args.checkpoints)
    specs: list[AgentSpec] = []
    for path, label in ckpts:
        if args.mode in ("net", "both"):
            specs.append(AgentSpec(path, label, "net", 0))
        if args.mode in ("az", "both"):
            specs += [AgentSpec(path, label, "az", s) for s in args.az_sims]
    opponents = ["random"] if args.opponent == "random" else [(s, args.mcts_rollouts) for s in args.mcts_sims]

    PLOTS.mkdir(parents=True, exist_ok=True)
    run_tag = args.run or Path(ckpts[0][0]).parent.name
    stem = args.name or f"vs_{args.opponent}_{args.game}_{run_tag}_{args.mode}_g{args.games}"
    results = run_matches(args.game, specs, opponents, args.games, args.seed, args.workers)

    out_json = Path(args.out) if args.out else PLOTS / f"{stem}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(
        {"game": args.game, "games": args.games, "seed": args.seed, "mcts_rollouts": args.mcts_rollouts,
         "results": results}, indent=1))
    for r in results:
        vals = "  ".join(f"{m} {_metric(r, m):.2f}" for m in args.metric)
        print(f"  {r['agent_name']:>18} vs {r['opponent']:>14}:  W {r['wins']:>3}  D {r['draws']:>3}  L {r['losses']:>3}   {vals}")

    if args.out:
        return
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    plot_fn = plot_vs_random if args.opponent == "random" else plot_vs_mcts
    plot_fn(results, specs, args.game, args.games, args.metric, PLOTS / f"{stem}.png")
    print("saved", PLOTS / f"{stem}.png", "and .json")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
