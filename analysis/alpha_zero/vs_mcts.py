"""
Trained networks vs pure MCTS: how strong is a checkpoint, with and without search?

    uv run python -m analysis.alpha_zero.vs_mcts --run ttt                          # latest.pt, net + az(50) vs MCTS 50/200/800
    uv run python -m analysis.alpha_zero.vs_mcts --run ttt --iters 1 5 10 30 --mode az --az-sims 25 100
    uv run python -m analysis.alpha_zero.vs_mcts --checkpoints checkpoints/ttt/iter_030.pt --mcts-sims 100 400 1600
    uv run python -m analysis.alpha_zero.vs_mcts --game ultimate --run ult --mcts-sims 200 800 --games 20 --mcts-rollouts 2

Agents under test: ``net`` = the raw network (argmax of the policy head, no search),
``az`` = network + MCTS with ``--az-sims`` simulations. Opponent: pure MCTS with
random rollouts (``--mcts-sims`` x ``--mcts-rollouts``), one point per budget on the
x axis. Every (agent, opponent) pair plays ``--games`` games with alternating colours;
each game is one task on a bounded process pool. Colour = checkpoint, line style = mode.
Results are saved as JSON next to the plot in ``analysis/alpha_zero/plots/``.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PLOTS = Path(__file__).parent / "plots"
CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"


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


def play_one(game_name: str, spec: AgentSpec, opp: tuple[int, int], game_index: int, seed: int) -> int:
    """One game of ``spec`` vs pure MCTS ``opp = (sims, rollouts)``. Even indices: spec is X.
    Returns the outcome from spec's view (+1 win, 0 draw, -1 loss)."""
    from agents import AlphaZeroAgent, MCTSAgent, NetAgent, play_game
    from games import make_game
    game = make_game(game_name)
    net = _net(spec.checkpoint)
    a = NetAgent(net, seed=seed) if spec.mode == "net" else AlphaZeroAgent(net, spec.sims, seed=seed)
    b = MCTSAgent(opp[0], n_rollouts=opp[1], seed=seed + 1)
    if game_index % 2 == 0:
        outcome, _ = play_game(game, {1: a, -1: b})
        return int(outcome)
    outcome, _ = play_game(game, {1: b, -1: a})
    return int(-outcome)


def run_matches(game_name, specs, opponents, games, seed, workers):
    pairs = [(s, o) for s in specs for o in opponents]
    tasks = [(pair, i) for pair in pairs for i in range(games)]
    tasks.sort(key=lambda t: -(t[0][1][0] * t[0][1][1] + t[0][0].sims))  # heaviest first
    tally = {pair: {"wins": 0, "draws": 0, "losses": 0} for pair in pairs}
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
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
    return [{"agent": asdict(s), "agent_name": s.name, "opp_sims": o[0], "opp_rollouts": o[1],
             "games": games, **tally[(s, o)]} for s, o in pairs]


# ------------------------------------------------------------------ plot
def _metric(r, metric):
    n = r["games"]
    return {"win": r["wins"] / n, "loss": r["losses"] / n, "score": (r["wins"] + 0.5 * r["draws"]) / n}[metric]


def plot(results, specs, game_name, games, metric, out_png):
    import matplotlib.pyplot as plt

    opp_list = sorted({(r["opp_sims"], r["opp_rollouts"]) for r in results})
    labels = list(dict.fromkeys(s.label for s in specs))          # checkpoint order as given
    cmap = plt.get_cmap("viridis")
    colors = {lab: cmap(i / max(len(labels) - 1, 1)) for i, lab in enumerate(labels)}
    az_sims = sorted({s.sims for s in specs if s.mode == "az"})
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    x_pos = {o: i for i, o in enumerate(opp_list)}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for k, s in enumerate(specs):
        rows = sorted([r for r in results if r["agent_name"] == s.name], key=lambda r: (r["opp_sims"], r["opp_rollouts"]))
        xs = np.array([x_pos[(r["opp_sims"], r["opp_rollouts"])] for r in rows], dtype=float)
        ys = np.array([_metric(r, metric) for r in rows])
        err = np.sqrt(np.clip(ys * (1 - ys), 0, None) / games)   # binomial standard error
        jitter = (k - (len(specs) - 1) / 2) * 0.05
        style = dict(ls="--", marker="x", ms=8) if s.mode == "net" else \
            dict(ls="-", marker=markers[az_sims.index(s.sims) % len(markers)], ms=7)
        ax.errorbar(xs + jitter, ys, yerr=err, color=colors[s.label], lw=1.3, capsize=3, alpha=0.9,
                    label=s.name, **style)
    ax.set_xticks(range(len(opp_list)))
    ax.set_xticklabels([f"{o[0]}" + (f" x{o[1]}" if o[1] != 1 else "") for o in opp_list])
    ax.set_xlabel("opponent: pure MCTS simulations per move (x rollouts per leaf)")
    ax.set_ylabel({"win": "win rate", "loss": "loss rate", "score": "score  (win + draw/2)"}[metric])
    ax.set_ylim(-0.03, 1.03)
    ax.axhline(0.5, color="#999", lw=0.8, ls="--")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, title="agent (dashed = raw net, solid = net + MCTS)", title_fontsize=8)
    ax.set_title(f"{game_name}: trained networks vs pure MCTS, {games} games per point", fontsize=10)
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
            out.append((str(p), p.parent.name + "/" + p.stem if p.stem in ("latest",) else p.stem.replace("iter_", "iter ")))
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
    p.add_argument("--mcts-sims", type=int, nargs="+", default=[50, 200, 800], help="opponent budgets (x axis)")
    p.add_argument("--mcts-rollouts", type=int, default=1, help="opponent rollouts per leaf")
    p.add_argument("--games", type=int, default=20, help="games per (agent, opponent) pair, colours alternate")
    p.add_argument("--metric", default="score", choices=["win", "loss", "score"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    p.add_argument("--name", default=None, help="output file stem")
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)

    ckpts = resolve_checkpoints(args.run, args.iters, args.checkpoints)
    specs: list[AgentSpec] = []
    for path, label in ckpts:
        if args.mode in ("net", "both"):
            specs.append(AgentSpec(path, label, "net", 0))
        if args.mode in ("az", "both"):
            specs += [AgentSpec(path, label, "az", s) for s in args.az_sims]
    opponents = [(s, args.mcts_rollouts) for s in args.mcts_sims]

    PLOTS.mkdir(parents=True, exist_ok=True)
    run_tag = args.run or Path(ckpts[0][0]).parent.name
    stem = args.name or f"vs_mcts_{args.game}_{run_tag}_{args.mode}_g{args.games}"
    results = run_matches(args.game, specs, opponents, args.games, args.seed, args.workers)

    (PLOTS / f"{stem}.json").write_text(json.dumps(
        {"game": args.game, "games": args.games, "seed": args.seed, "mcts_rollouts": args.mcts_rollouts,
         "results": results}, indent=1))
    for r in results:
        print(f"  {r['agent_name']:>18} vs mcts {r['opp_sims']:>5}x{r['opp_rollouts']}:  "
              f"W {r['wins']:>2}  D {r['draws']:>2}  L {r['losses']:>2}   {args.metric} {_metric(r, args.metric):.2f}")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    plot(results, specs, args.game, args.games, args.metric, PLOTS / f"{stem}.png")
    print("saved", PLOTS / f"{stem}.png", "and .json")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
