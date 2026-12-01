"""
Train an AlphaZero-style agent by self-play.

    uv run train connect2                                 # ~seconds; solves the game
    uv run train tictactoe --iters 40 --games 50 --sims 100 --eval-games 10
    uv run train tictactoe --no-plot --run ttt_a            # headless
    uv run train ultimate --iters 60 --games 100 --sims 400 --hidden 512 --layers 3 --batch 512 --passes 0.5 --run uttt_6, named run
    uv run play tictactoe --x az --o human --checkpoint checkpoints/ttt_a/latest.pt
    uv run play tictactoe --x net --o minimax --checkpoint checkpoints/ttt_a/latest.pt --ui text

Outputs go to checkpoints/<run>/: iter_XXX.pt, latest.pt, metrics.json, config.json, curves.png and
resume.pt. Re-running the same command resumes from resume.pt (after a crash / preemption, or with a
larger --iters to extend); --fresh starts over. A run directory without a bundle is never overwritten.
"""
from __future__ import annotations

import argparse

from games import GAMES
from training.loop import CHECKPOINTS, SOLVABLE, TrainConfig, train


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("game", choices=sorted(GAMES))
    p.add_argument("--iters", type=int, default=20, help="training iterations")
    p.add_argument("--games", type=int, default=20, help="self-play games per iteration")
    p.add_argument("--sims", type=int, default=50, help="MCTS simulations per move in self-play")
    p.add_argument("--c", type=float, default=1.4, help="PUCT exploration constant")
    p.add_argument("--alpha", type=float, default=None, help="Dirichlet alpha (default 10/action_size)")
    p.add_argument("--eps", type=float, default=0.25, help="Dirichlet mixing weight at the root")
    p.add_argument("--temp-moves", type=int, default=2, help="plies sampled with temperature 1")
    p.add_argument("--window", type=int, default=10, help="replay window in iterations")
    p.add_argument("--no-augment", action="store_true", help="disable symmetry augmentation")
    p.add_argument("--passes", type=float, default=0.5,
                   help="training budget per iteration: passes over each distinct buffer position (steps adapt to buffer size)")
    p.add_argument("--min-steps", type=int, default=20, help="floor on steps per iteration (matters only for tiny buffers)")
    p.add_argument("--steps", type=int, default=None, help="override: fixed gradient steps per iteration (ignores --passes)")
    p.add_argument("--batch", type=int, default=256, help="minibatch size")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    p.add_argument("--value-weight", type=float, default=1.0, help="weight of the value MSE in the loss (policy CE = 1)")
    p.add_argument("--arch", default="mlp", choices=["mlp", "conv", "resnet"], help="network trunk")
    p.add_argument("--hidden", type=int, default=128, help="mlp width")
    p.add_argument("--layers", type=int, default=2, help="mlp / conv depth, resnet blocks")
    p.add_argument("--channels", type=int, default=64, help="conv / resnet width")
    p.add_argument("--norm", default=None, choices=["rms", "layer", "batch", "none"],
                   help="normalization (default: none for mlp, rms for resnet)")
    p.add_argument("--eval-games", type=int, default=0, help="arena games per evaluation (0 = off)")
    p.add_argument("--eval-every", type=int, default=1, help="run the arena every n iterations (and on the last)")
    p.add_argument("--eval-sims", type=int, default=None, help="sims for the arena agent (default --sims)")
    p.add_argument("--eval-opponent", default=None, choices=["minimax", "mcts", "random"],
                   help="arena opponent (default: minimax on connect2/tictactoe, mcts otherwise); "
                        "random is the most sensitive yardstick for a weak agent")
    p.add_argument("--eval-opp-sims", type=int, default=200, help="pure-MCTS arena opponent: simulations per move")
    p.add_argument("--eval-opp-rollouts", type=int, default=1, help="pure-MCTS arena opponent: rollouts per leaf")
    p.add_argument("--run", default=None, help="run name (checkpoints/<run>/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="processes for self-play / arena (default: all cores; 1 = in-process)")
    p.add_argument("--ckpt-every", type=int, default=1, help="keep iter_XXX.pt every n iterations (latest.pt always)")
    p.add_argument("--fresh", action="store_true", help="start over even if checkpoints/<run>/ holds a resume bundle")
    p.add_argument("--no-plot", action="store_true", help="do not open the live learning-curve window")
    args = p.parse_args(argv)

    cfg = TrainConfig(game=args.game, iterations=args.iters, games_per_iter=args.games, n_simulations=args.sims,
                      c=args.c, dirichlet_alpha=args.alpha, dirichlet_eps=args.eps, temperature_moves=args.temp_moves,
                      window=args.window, augment=not args.no_augment, passes=args.passes, min_steps=args.min_steps, steps=args.steps, batch_size=args.batch,
                      lr=args.lr, weight_decay=args.wd, value_weight=args.value_weight, arch=args.arch, hidden=args.hidden, n_layers=args.layers, channels=args.channels, norm=args.norm,
                      eval_games=args.eval_games, eval_every=args.eval_every, eval_sims=args.eval_sims,
                      eval_opponent=args.eval_opponent or ("minimax" if args.game in SOLVABLE else "mcts"),
                      eval_opp_sims=args.eval_opp_sims, eval_opp_rollouts=args.eval_opp_rollouts,
                      workers=args.workers, ckpt_every=args.ckpt_every, fresh=args.fresh, run_name=args.run, seed=args.seed)
    out_dir = CHECKPOINTS / cfg.name

    from training.plot import LearningCurves
    curves = LearningCurves(f"AlphaZero on {cfg.game}: {cfg.games_per_iter} games x {cfg.n_simulations} sims / iteration",
                            live=not args.no_plot)
    metrics: list[dict] = []

    def on_iteration(m):
        metrics.append(m)
        curves.update(metrics)

    try:
        train(cfg, on_iteration=on_iteration, out_dir=out_dir)
    finally:
        if metrics:
            curves.update(metrics)
            curves.save(out_dir / "curves.png")
            print("saved", out_dir / "curves.png")
    if not args.no_plot:
        import matplotlib.pyplot as plt
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
