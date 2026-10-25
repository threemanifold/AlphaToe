"""
Checkpoint vs checkpoint: two AlphaZero agents (net + MCTS) play each other, colours alternating.

    uv run python -m analysis.alpha_zero.head_to_head --game ultimate \\
        --a checkpoints/uttt_9/iter_080.pt --b checkpoints/uttt_9/iter_090.pt --sims 400 --games 100

Prints wins/draws/losses from A's view and the score (win + draw/2); saves a JSON next to the
other analysis results. Each game is one task on a process pool (workers load each net once).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from analysis.alpha_zero.vs_mcts import PLOTS

_NETS: dict = {}


def _init():
    import torch
    torch.set_num_threads(1)


def _net(path):
    if path not in _NETS:
        from agents.network import PolicyValueNet
        _NETS[path] = PolicyValueNet.load(path)
    return _NETS[path]


def play_one(game_name, a_path, b_path, sims_a, sims_b, i, seed, temp_moves=0):
    """One game; returns the outcome from A's view. With ``temp_moves`` > 0 both agents sample
    their first ``temp_moves`` plies from the visit counts (temperature 1) so that two
    deterministic agents do not replay the same two games over and over."""
    from agents import AlphaZeroAgent
    from games import make_game
    game = make_game(game_name)
    a = AlphaZeroAgent(_net(a_path), sims_a, seed=seed)
    b = AlphaZeroAgent(_net(b_path), sims_b, seed=seed + 1)
    agents = {1: a, -1: b} if i % 2 == 0 else {1: b, -1: a}
    state = game.initial_state()
    for ag in agents.values():
        ag.reset()
    ply = 0
    while not state.is_terminal:
        ag = agents[state.player]
        ag.temperature = 1.0 if ply < temp_moves else 0.0
        action, _ = ag.act(game, state)
        state = game.next_state(state, action)
        ply += 1
    return int(state.outcome) if i % 2 == 0 else int(-state.outcome)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--sims", type=int, default=400, help="simulations per move for both (or use --sims-a/--sims-b)")
    ap.add_argument("--sims-a", type=int, default=None); ap.add_argument("--sims-b", type=int, default=None)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp-moves", type=int, default=0,
                    help="sample the first N plies from the visit counts (temperature 1); 0 = greedy throughout")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None, help="write the JSON here instead of plots/h2h_...json (the arena)")
    args = ap.parse_args(argv)
    sa, sb = args.sims_a or args.sims, args.sims_b or args.sims
    workers = args.workers or int(os.environ.get("AZ_WORKERS") or 0) or os.cpu_count()
    t0 = time.time(); tally = {"wins": 0, "draws": 0, "losses": 0}
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        futs = [ex.submit(play_one, args.game, args.a, args.b, sa, sb, i, args.seed * 1_000_003 + 2 * i, args.temp_moves) for i in range(args.games)]
        for k, f in enumerate(as_completed(futs), 1):
            o = f.result(); tally["wins" if o == 1 else "draws" if o == 0 else "losses"] += 1
            if k % max(1, args.games // 10) == 0 or k == args.games:
                print(f"\r  {k}/{args.games} games, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    n = args.games; score = (tally["wins"] + 0.5 * tally["draws"]) / n
    la, lb = f"{Path(args.a).parent.name}/{Path(args.a).stem}", f"{Path(args.b).parent.name}/{Path(args.b).stem}"
    print(f"{la} ({sa} sims) vs {lb} ({sb} sims): W {tally['wins']} D {tally['draws']} L {tally['losses']}  "
          f"score {score:.2f} (A's view, SE ~{(0.5 / n ** 0.5):.2f})  in {time.time() - t0:.0f}s")
    PLOTS.mkdir(parents=True, exist_ok=True)
    stem = f"h2h_{args.game}_{Path(args.a).parent.name}_{Path(args.a).stem}_vs_{Path(args.b).parent.name}_{Path(args.b).stem}_g{n}"
    out = Path(args.out) if args.out else PLOTS / (stem + (f"_t{args.temp_moves}" if args.temp_moves else "") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**vars(args), **tally, "score_a": score}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
