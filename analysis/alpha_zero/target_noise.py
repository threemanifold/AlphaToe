"""
How noisy are the search targets? Re-search the held-out positions of a dataset and compare.

    uv run python -m analysis.alpha_zero.target_noise --dataset uttt8_it90_1000g
    uv run modal run infra/modal_app.py --wait --cmd "analysis.alpha_zero.target_noise --dataset uttt8_it90_1000g"

Self-play is deterministic given (checkpoint, seed), so the held-out games (same split as
fit_archs) are replayed with their original seeds to recover the board states and the
recorded visit distributions pi1 / root values v1. Every position is then searched again:

  pi2, v2: fresh tree, same settings (400 sims, Dirichlet root noise), new seed
  pi3, v3: fresh tree, no root noise, new seed

Reported: mean KL(pi1 || pi2) and KL(pi1 || pi3) -- the run-to-run disagreement of the search
itself, i.e. the part of a network's KL that is not learnable (the floor is roughly half the
two-run KL, see the discussion) -- plus MSE(v1, v2), MSE(v1, z), MSE(v2, z): how noisy the
root value is and how it compares to the game outcome as a value target.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from analysis.alpha_zero.fit_archs import DATASETS, PLOTS, load_dataset, split_by_game
from analysis.alpha_zero.gen_dataset import resolve_checkpoint


def task(game_name, ckpt, game_index, replay_seed, new_seed, kw):
    """Replay one game (states + recorded pi1/v1), then re-search each state with and without noise."""
    from agents.evaluators import NetworkEvaluator
    from agents.mcts import MCTS, Node
    from games import make_game
    from training.workers import cached_net
    game = make_game(game_name)
    net = cached_net(ckpt, 0)
    ev = NetworkEvaluator(net)
    # --- replay exactly as training.selfplay.play_selfplay_game does
    search = MCTS(game, ev, rule="puct", c=kw["c"], dirichlet_alpha=kw["dirichlet_alpha"] or 10.0 / game.action_size,
                  dirichlet_eps=kw["dirichlet_eps"], seed=replay_seed)
    state = game.initial_state(); root = Node(state, 1.0); ply = 0
    states, pi1, v1 = [], [], []
    while not state.is_terminal:
        search.run(root, kw["n_simulations"]); info = search.root_info(root)
        states.append(state); pi1.append(info["policy"]); v1.append(info["value"])
        action = search.choose(root, temperature=1.0 if ply < kw["temperature_moves"] else 0.0)
        root = root.children[action]; state = root.state; ply += 1
    z = np.array([state.outcome * s.player for s in states], dtype=np.float32)
    # --- re-search: fresh tree per position, new seeds, with / without root noise
    pi2, v2, pi3, v3 = [], [], [], []
    for i, s in enumerate(states):
        m = MCTS(game, ev, rule="puct", c=kw["c"], dirichlet_alpha=kw["dirichlet_alpha"] or 10.0 / game.action_size,
                 dirichlet_eps=kw["dirichlet_eps"], seed=new_seed + 2 * i)
        r = m.run(Node(s, 1.0), kw["n_simulations"]); info = m.root_info(r); pi2.append(info["policy"]); v2.append(info["value"])
        m = MCTS(game, ev, rule="puct", c=kw["c"], dirichlet_alpha=None, seed=new_seed + 2 * i + 1)
        r = m.run(Node(s, 1.0), kw["n_simulations"]); info = m.root_info(r); pi3.append(info["policy"]); v3.append(info["value"])
    return game_index, np.array(pi1), np.array(pi2), np.array(pi3), np.array(v1), np.array(v2), np.array(v3), z


def kl(p, q, eps=1e-9):
    p = p.astype(np.float64); q = q.astype(np.float64)
    return (p * (np.log(p + eps) - np.log(q + eps))).sum(-1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=0, help="must match fit_archs --seed")
    ap.add_argument("--max-games", type=int, default=None, help="use only this many held-out games")
    ap.add_argument("--new-seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    d, meta, path = load_dataset(args.dataset)
    ckpt = resolve_checkpoint(meta["checkpoint_resolved"]) if Path(meta["checkpoint_resolved"]).exists() \
        else resolve_checkpoint(meta["checkpoint"])
    _, te = split_by_game(d, args.test_frac, args.split_seed)
    held_games = sorted(set(d["game"][te].tolist()))[: args.max_games]
    rng = np.random.default_rng(meta["seed"])
    seeds = [int(rng.integers(2**31)) for _ in range(meta["games"])]      # same sequence as gen_dataset
    kw = dict(n_simulations=meta["sims"], c=meta["c"], dirichlet_alpha=meta["alpha"], dirichlet_eps=meta["eps"],
              temperature_moves=meta["temp_moves"])
    workers = args.workers or int(os.environ.get("AZ_WORKERS") or 0) or os.cpu_count()
    print(f"{len(held_games)} held-out games from {path.name}; checkpoint {Path(ckpt).parent.name}/{Path(ckpt).name}; "
          f"{kw['n_simulations']} sims; {workers} workers")

    t0 = time.time(); res = {}
    from training.workers import init_worker
    with ProcessPoolExecutor(workers, initializer=init_worker) as ex:
        futs = [ex.submit(task, args.game, ckpt, g, seeds[g], args.new_seed + 100_003 * g, kw) for g in held_games]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result(); res[r[0]] = r[1:]
            if k % max(1, len(futs) // 10) == 0 or k == len(futs):
                print(f"\r  {k}/{len(futs)} games, {time.time() - t0:.0f}s", end="", flush=True)
    print()

    # --- replay check: recorded targets must equal the dataset's
    mism = 0; n_pos = 0
    for g in held_games:
        sel = d["game"] == g
        pi_ds = d["policy"][sel].astype(np.float32); pi_rp = res[g][0]
        n_pos += len(pi_rp)
        if pi_ds.shape != pi_rp.shape or np.abs(pi_ds - pi_rp).max() > 2e-3:
            mism += 1
    print(f"replay check: {len(held_games) - mism}/{len(held_games)} games reproduce the recorded targets "
          f"({n_pos} positions)" + ("" if mism == 0 else "  <-- MISMATCH, results below are not a clean comparison"))

    pi1 = np.concatenate([res[g][0] for g in held_games]); pi2 = np.concatenate([res[g][1] for g in held_games])
    pi3 = np.concatenate([res[g][2] for g in held_games])
    v1 = np.concatenate([res[g][3] for g in held_games]); v2 = np.concatenate([res[g][4] for g in held_games])
    v3 = np.concatenate([res[g][5] for g in held_games]); z = np.concatenate([res[g][6] for g in held_games])
    H1 = float(-(pi1 * np.log(np.where(pi1 > 0, pi1, 1))).sum(-1).mean())
    out = {
        "positions": int(len(z)), "target_entropy_H": H1,
        "kl_recorded_vs_rerun_noisy": float(kl(pi1, pi2).mean()),
        "kl_recorded_vs_rerun_noiseless": float(kl(pi1, pi3).mean()),
        "kl_rerun_noisy_vs_recorded": float(kl(pi2, pi1).mean()),
        "floor_estimate_half_two_run_kl": float(kl(pi1, pi2).mean() / 2),
        "argmax_agreement_noisy": float((pi1.argmax(-1) == pi2.argmax(-1)).mean()),
        "argmax_agreement_noiseless": float((pi1.argmax(-1) == pi3.argmax(-1)).mean()),
        "mse_v1_v2": float(np.mean((v1 - v2) ** 2)), "mse_v1_v3": float(np.mean((v1 - v3) ** 2)),
        "mse_v1_z": float(np.mean((v1 - z) ** 2)), "mse_v2_z": float(np.mean((v2 - z) ** 2)),
        "var_z": float(np.var(z)),
        "mse_avg_v_z": float(np.mean(((v1 + v2) / 2 - z) ** 2)),
    }
    print(json.dumps(out, indent=1))
    PLOTS.mkdir(parents=True, exist_ok=True)
    (PLOTS / f"target_noise_{path.stem}.json").write_text(json.dumps({"dataset": str(path), "meta": meta, **out}, indent=1))
    np.savez_compressed(DATASETS / f"target_noise_{path.stem}.npz", pi1=pi1, pi2=pi2, pi3=pi3, v1=v1, v2=v2, v3=v3, z=z)
    print(f"saved {PLOTS / f'target_noise_{path.stem}.json'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
