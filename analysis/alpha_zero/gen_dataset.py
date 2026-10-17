"""
Generate a fixed self-play dataset from a checkpoint (for offline architecture / training experiments).

    uv run python -m analysis.alpha_zero.gen_dataset --game ultimate --checkpoint checkpoints/uttt_8_attempt1/iter_090.pt \\
        --games 1000 --sims 400 --name uttt8_it90_1000g
    # on Modal (checkpoint path is resolved under AZ_OUT_DIR there):
    uv run modal run --detach infra/modal_app.py --cmd "analysis.alpha_zero.gen_dataset --game ultimate \\
        --checkpoint checkpoints/uttt_8_attempt1/iter_090.pt --games 1000 --sims 400 --name uttt8_it90_1000g"

Games are played exactly like training self-play (PUCT + network, Dirichlet root noise,
temperature for the first ``--temp-moves`` plies), one game per task on a process pool.
Output: ``datasets/<name>.npz`` under the output root (``AZ_OUT_DIR`` or analysis/alpha_zero)
with per-position arrays: obs (uint8), policy (float16), mask (bool), z (int8, mover's
view), game (int32), ply (int16); plus the per-game outcomes and the generation settings.
Positions are stored *without* symmetry augmentation; split by ``game`` to avoid leakage.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT_ROOT = Path(os.environ["AZ_OUT_DIR"]) if os.environ.get("AZ_OUT_DIR") else Path(__file__).parent
DATASETS = OUT_ROOT / "datasets"


def resolve_checkpoint(path: str) -> str:
    p = Path(path)
    if p.exists():
        return str(p)
    alt = Path(os.environ.get("AZ_OUT_DIR", ".")) / path
    if alt.exists():
        return str(alt)
    raise SystemExit(f"checkpoint not found: {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--c", type=float, default=1.4)
    ap.add_argument("--temp-moves", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=None, help="Dirichlet alpha (default 10/action_size)")
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--name", required=True, help="output stem: datasets/<name>.npz")
    args = ap.parse_args(argv)

    from training.workers import init_worker, selfplay_task
    ckpt = resolve_checkpoint(args.checkpoint)
    kw = dict(n_simulations=args.sims, c=args.c, dirichlet_alpha=args.alpha, dirichlet_eps=args.eps,
              temperature_moves=args.temp_moves)
    workers = args.workers or int(os.environ.get("AZ_WORKERS") or 0) or os.cpu_count()
    rng = np.random.default_rng(args.seed)
    seeds = [int(rng.integers(2**31)) for _ in range(args.games)]
    t0 = time.time()
    results = [None] * args.games
    with ProcessPoolExecutor(workers, initializer=init_worker) as ex:
        futs = {ex.submit(selfplay_task, args.game, ckpt, 0, kw, i, seeds[i], False): i for i in range(args.games)}
        for k, f in enumerate(as_completed(futs), 1):
            i, samples, outcome, _ = f.result()
            results[i] = (samples, outcome)
            if k % max(1, args.games // 20) == 0 or k == args.games:
                print(f"\r  {k}/{args.games} games, {time.time() - t0:.0f}s", end="", flush=True)
    print()

    obs, pol, mask, z, game_id, ply = [], [], [], [], [], []
    outcomes = []
    for g, (samples, outcome) in enumerate(results):
        outcomes.append(outcome)
        for p, s in enumerate(samples):
            obs.append(s.obs.astype(np.uint8)); pol.append(s.policy.astype(np.float16)); mask.append(s.mask)
            z.append(int(s.value)); game_id.append(g); ply.append(p)
    DATASETS.mkdir(parents=True, exist_ok=True)
    out = DATASETS / f"{args.name}.npz"
    np.savez_compressed(out, obs=np.stack(obs), policy=np.stack(pol), mask=np.stack(mask),
                        z=np.array(z, dtype=np.int8), game=np.array(game_id, dtype=np.int32),
                        ply=np.array(ply, dtype=np.int16), outcomes=np.array(outcomes, dtype=np.int8),
                        meta=json.dumps({**vars(args), "checkpoint_resolved": ckpt, "positions": len(z),
                                         "seconds": time.time() - t0}))
    outcomes = np.array(outcomes)
    print(f"{args.games} games, {len(z)} positions ({len(z) / args.games:.1f} per game), draws {np.mean(outcomes == 0):.2f}, "
          f"X wins {np.mean(outcomes == 1):.2f} -> {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
