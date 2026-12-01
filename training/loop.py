"""
The AlphaZero iteration loop.

    for it in range(iterations):
        samples = self-play ``games_per_iter`` games with the current net
        buffer.add_iteration(samples)              # sliding window
        trainer.train(buffer, steps)               # steps = passes * distinct positions / batch (constant repetition)
        exact_eval(net) if the game is solvable    # diagnostic vs minimax
        optional arena: AlphaZeroAgent vs minimax / pure MCTS / random  # noisier, closer to "does it play well"
        checkpoint + metrics.json + learning-curve png

No arena gating: the newest weights always generate the next iteration's games.

Resume: after every iteration a bundle ``resume.pt`` (weights, optimizer, replay window,
RNG states, metrics) is written atomically to the run directory. Starting the same
command again continues from it, so a preempted / interrupted run picks up where it
stopped and a finished run can be extended with a larger ``iterations``. An existing
run directory without a bundle is never overwritten unless ``fresh`` is set.

Self-play and arena games run on a process pool (``workers``; 1 = in-process).
The pool lives for the whole run; each game is one task seeded by (run seed,
iteration, game index), and results are sorted by game index before they enter
the buffer, so the run is identical for any number of workers.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from agents import make_net
from agents.network import PolicyValueNet, default_norm
from games import make_game
from .buffer import ReplayBuffer
from .exact_eval import exact_eval, solve
from .selfplay import play_selfplay_game
from .trainer import Trainer
from .workers import arena_game, arena_task, make_pool, selfplay_task

SOLVABLE = {"connect2", "tictactoe"}
# AZ_OUT_DIR: root for all outputs (checkpoints/, analysis plots). Default: the repo. Set by infra wrappers.
OUT_ROOT = Path(os.environ.get("AZ_OUT_DIR", Path(__file__).resolve().parent.parent))
CHECKPOINTS = OUT_ROOT / "checkpoints"


def default_workers() -> int:
    """AZ_WORKERS if set (containers often report the host's cores), else all cores."""
    return int(os.environ.get("AZ_WORKERS") or os.cpu_count() or 1)


@dataclass
class TrainConfig:
    game: str = "connect2"
    iterations: int = 20
    games_per_iter: int = 20
    n_simulations: int = 50
    c: float = 1.4
    dirichlet_alpha: float | None = None      # None -> 10 / action_size
    dirichlet_eps: float = 0.25
    temperature_moves: int = 2
    window: int = 10
    augment: bool = True
    passes: float = 0.5                        # training budget: passes over each distinct buffer position per iteration
    min_steps: int = 20                        # floor on steps per iteration (tiny games have tiny buffers and cannot overfit)
    steps: int | None = None                   # override: fixed gradient steps per iteration (ignores `passes`)
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    value_weight: float = 1.0                  # weight of the value MSE in the loss (policy CE has weight 1)
    arch: str = "mlp"                          # "mlp", "conv" or "resnet" (see agents/network.py)
    hidden: int = 128                          # mlp width
    n_layers: int = 2                          # mlp or conv depth, resnet blocks
    channels: int = 64                         # conv / resnet width
    norm: str | None = None                    # normalization ("rms", "layer", "batch", "none"); None: the arch's default
    eval_games: int = 0                        # arena games per evaluation (0 = skip)
    eval_every: int = 1                        # run the arena every n iterations (always on the last one)
    eval_sims: int | None = None               # sims for the arena agent (None -> n_simulations)
    eval_opponent: str = "minimax"             # "minimax" (solved games), "mcts" (pure rollout MCTS) or "random"
    eval_opp_sims: int = 200                   # opponent budget when eval_opponent == "mcts"
    eval_opp_rollouts: int = 1
    workers: int | None = None                 # processes for self-play / arena (None = AZ_WORKERS or all cores, 1 = in-process)
    ckpt_every: int = 1                        # keep iter_XXX.pt every n iterations (latest.pt is always written)
    fresh: bool = False                        # start over even if the run directory holds a resume bundle
    run_name: str | None = None
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.norm = default_norm(self.arch, self.norm)   # saved runs compare the resolved value on resume

    @property
    def name(self) -> str:
        return self.run_name or f"{self.game}_s{self.n_simulations}_g{self.games_per_iter}"


def arena(game, net, n_games: int, n_simulations: int, seed: int, opponent: str = "minimax",
          opp_sims: int = 200, opp_rollouts: int = 1, pool=None, path: str | None = None,
          version=None) -> dict[str, float]:
    """AZ agent vs a fixed opponent, alternating colours. Score in [-1, 1] from the AZ agent's view."""
    if pool is None:
        outcomes = [arena_game(game, net, n_simulations, opponent, opp_sims, opp_rollouts, i, seed + i)
                    for i in range(n_games)]
    else:
        futs = [pool.submit(arena_task, game.name, path, version, n_simulations, opponent, opp_sims, opp_rollouts,
                            i, seed + i) for i in range(n_games)]
        outcomes = [f.result() for f in futs]
    score = sum(outcomes)
    draws = sum(o == 0 for o in outcomes)
    return {"eval_score": score / n_games, "eval_draw_rate": draws / n_games, "eval_games": n_games,
            "eval_opponent": f"mcts({opp_sims}x{opp_rollouts})" if opponent == "mcts" else opponent}


ARCH_KEYS = ("game", "arch", "hidden", "n_layers", "channels", "norm")   # must match to resume


def save_resume(path: Path, it: int, cfg, net, trainer, buffer, rng, visited, metrics, t_elapsed: float) -> None:
    """Atomic write of everything needed to continue the run after iteration ``it``."""
    bundle = {"iteration": it, "config": asdict(cfg), "net": net.state_dict(), "trainer": trainer.state_dict(),
              "buffer": buffer.state(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
              "visited": list(visited), "metrics": metrics, "t_elapsed": t_elapsed}
    tmp = path.with_suffix(".tmp")
    torch.save(bundle, tmp)
    os.replace(tmp, path)


def train(cfg: TrainConfig, on_iteration: Callable[[dict], None] | None = None,
          out_dir: Path | None = None, verbose: bool = True) -> tuple[PolicyValueNet, list[dict]]:
    """Runs the loop; returns (net, metrics). Checkpoints, metrics.json and the resume bundle go to
    ``out_dir`` (default ``checkpoints/<run name>/``). Resumes automatically if a bundle is there."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    game = make_game(cfg.game)
    net = make_net(game, arch=cfg.arch, hidden=cfg.hidden, n_layers=cfg.n_layers, channels=cfg.channels, norm=cfg.norm)
    buffer = ReplayBuffer(game, window=cfg.window, augment=cfg.augment)
    trainer = Trainer(net, lr=cfg.lr, weight_decay=cfg.weight_decay, batch_size=cfg.batch_size,
                      value_weight=cfg.value_weight, seed=cfg.seed)
    solution = solve(game) if cfg.game in SOLVABLE else None
    if cfg.eval_games and cfg.eval_opponent == "minimax" and cfg.game not in SOLVABLE:
        raise ValueError(f"minimax arena is not feasible on {cfg.game}; use eval_opponent='mcts'")
    out_dir = Path(out_dir) if out_dir else CHECKPOINTS / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / "resume.pt"

    metrics: list[dict] = []
    visited: set = set()  # states seen in self-play so far, for the "visited" exact-eval metrics
    start_it, t_done = 1, 0.0
    if resume_path.exists() and not cfg.fresh:
        b = torch.load(resume_path, map_location="cpu", weights_only=False)
        saved = b["config"]
        bad = [k for k in ARCH_KEYS if saved.get(k) != getattr(cfg, k)]
        if bad:
            raise ValueError(f"cannot resume {out_dir}: {bad} differ from the saved run ({ {k: saved.get(k) for k in bad} })")
        net.load_state_dict(b["net"]); trainer.load_state_dict(b["trainer"]); buffer.load_state(b["buffer"])
        rng.bit_generator.state = b["rng"]; torch.set_rng_state(b["torch_rng"])
        visited = set(b["visited"]); metrics = b["metrics"]
        start_it, t_done = b["iteration"] + 1, b["t_elapsed"]
        if verbose:
            print(f"resuming {out_dir.name} from iteration {b['iteration']} ({len(buffer)} positions in the window, "
                  f"{t_done / 60:.1f} min done)")
    elif (out_dir / "metrics.json").exists() and not cfg.fresh:
        raise FileExistsError(f"{out_dir} already holds a run without a resume bundle; pass fresh=True / --fresh to overwrite")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    sp_kwargs = dict(n_simulations=cfg.n_simulations, c=cfg.c, dirichlet_alpha=cfg.dirichlet_alpha,
                     dirichlet_eps=cfg.dirichlet_eps, temperature_moves=cfg.temperature_moves)
    n_workers = cfg.workers or default_workers()
    pool = make_pool(n_workers) if n_workers > 1 else None
    weights_path = str(out_dir / "latest.pt")
    if verbose:
        print(f"{cfg.game}: {net.describe()}, {net.n_params()} params, {len(solution) if solution else '?'} states, "
              f"{cfg.iterations} iterations x {cfg.games_per_iter} games x {cfg.n_simulations} sims, "
              f"{n_workers} worker(s) -> {out_dir}")
    t_start = time.perf_counter() - t_done      # elapsed time continues across resumes
    try:
        for it in range(start_it, cfg.iterations + 1):
            _iteration(it, cfg, game, net, buffer, trainer, solution, visited, metrics, rng, sp_kwargs,
                       pool, weights_path, out_dir, verbose, on_iteration, t_start, resume_path)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        if verbose:
            total = time.perf_counter() - t_start
            print(f"total {total / 60:.1f} min for {len(metrics)} iteration(s) "
                  f"({total / max(len(metrics), 1):.1f}s each)")
    return net, metrics


def _selfplay(it, cfg, game, net, rng, sp_kwargs, pool, weights_path, want_states):
    """Plays the iteration's games (serially or on the pool); returns (samples, outcomes, states),
    ordered by game index so the buffer is the same either way."""
    seeds = [int(rng.integers(2**31)) for _ in range(cfg.games_per_iter)]
    if pool is None:
        results = []
        for i, seed in enumerate(seeds):
            samples, outcome, history = play_selfplay_game(game, net, seed=seed, **sp_kwargs)
            results.append((i, samples, outcome, [st for st, _, _ in history] if want_states else None))
    else:
        net.save(weights_path, iteration=it - 1, config=asdict(cfg))   # workers reload when `version` changes
        futs = [pool.submit(selfplay_task, game.name, weights_path, (it, "pre"), sp_kwargs, i, seed, want_states)
                for i, seed in enumerate(seeds)]
        results = sorted((f.result() for f in as_completed(futs)), key=lambda r: r[0])
    samples = [smp for _, smps, _, _ in results for smp in smps]
    outcomes = [o for _, _, o, _ in results]
    states = [st for _, _, _, sts in results if sts for st in sts]
    return samples, outcomes, states


def _iteration(it, cfg, game, net, buffer, trainer, solution, visited, metrics, rng, sp_kwargs,
               pool, weights_path, out_dir, verbose, on_iteration, t_start, resume_path):
    t0 = time.perf_counter()
    samples, outcomes, states = _selfplay(it, cfg, game, net, rng, sp_kwargs, pool, weights_path,
                                          want_states=solution is not None)
    visited.update(states)
    t_play = time.perf_counter() - t0
    # held-out losses: the fresh games are a test set for the current net *before* they enter the buffer
    fresh = (np.stack([smp.obs for smp in samples]).astype(np.float32), np.stack([smp.policy for smp in samples]).astype(np.float32),
             np.stack([smp.mask for smp in samples]), np.array([smp.value for smp in samples], dtype=np.float32))
    heldout = trainer.evaluate(*fresh)
    buffer.add_iteration(samples)
    # repetition is held constant: the step count follows the buffer size (few steps while the window fills)
    steps = cfg.steps if cfg.steps is not None else max(cfg.min_steps, round(cfg.passes * buffer.n_distinct / cfg.batch_size))
    losses = trainer.train(buffer, steps=steps)
    t_train = time.perf_counter() - t0 - t_play
    pols = fresh[1]
    target_entropy = float(-(pols * np.log(np.where(pols > 0, pols, 1.0))).sum(-1).mean())
    m = {"iteration": it, "n_samples": len(samples), "buffer_size": len(buffer), "buffer_distinct": buffer.n_distinct,
         "buffer_mb": buffer.nbytes / 1e6, "steps": steps,
         "passes_per_position": losses["samples_seen"] / buffer.n_distinct,   # symmetric copies count as the same position
         **heldout,
         "selfplay_draw_rate": float(np.mean(np.array(outcomes) == 0)),
         "selfplay_x_win_rate": float(np.mean(np.array(outcomes) == 1)),
         "game_length": len(samples) / len(outcomes),
         "target_entropy": target_entropy,   # CE = H(target) + KL, so loss_policy - target_entropy is the actual fit
         "t_selfplay": t_play, "t_train": t_train, "t_elapsed": time.perf_counter() - t_start, **losses}
    if solution is not None:
        m.update(exact_eval(game, net, solution, visited))
    if cfg.eval_games and (it % cfg.eval_every == 0 or it == cfg.iterations):
        t1 = time.perf_counter()
        if pool is not None:
            net.save(weights_path, iteration=it, config=asdict(cfg))
        m.update(arena(game, net, cfg.eval_games, cfg.eval_sims or cfg.n_simulations, seed=cfg.seed * 7919 + it,
                       opponent=cfg.eval_opponent, opp_sims=cfg.eval_opp_sims, opp_rollouts=cfg.eval_opp_rollouts,
                       pool=pool, path=weights_path, version=(it, "post")))
        m["t_eval"] = time.perf_counter() - t1
    metrics.append(m)
    if it % cfg.ckpt_every == 0 or it == cfg.iterations:
        net.save(out_dir / f"iter_{it:03d}.pt", iteration=it, config=asdict(cfg), metrics=m)
    net.save(out_dir / "latest.pt", iteration=it, config=asdict(cfg), metrics=m)
    t2 = time.perf_counter()
    save_resume(resume_path, it, cfg, net, trainer, buffer, rng, visited, metrics, time.perf_counter() - t_start)
    m["t_resume_save"] = time.perf_counter() - t2
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    if verbose:
        line = (f"it {it:3d}  buf {len(buffer):6d} pos/{m['buffer_mb']:.0f}MB ({steps} steps, {m['passes_per_position']:.2f} passes/pos)  "
                f"loss p {m['loss_policy']:.3f} v {m['loss_value']:.3f}  held-out p {m['heldout_loss_policy']:.3f} "
                f"v {m['heldout_loss_value']:.3f} (H {m['target_entropy']:.2f})  draws {m['selfplay_draw_rate']:.2f}")
        if solution is not None:
            line += (f"  | exact all/visited: policy {m['policy_acc']:.3f}/{m['policy_acc_visited']:.3f}"
                     f" value {m['value_acc']:.3f}/{m['value_acc_visited']:.3f} ({m['n_visited']}/{m['n_states']} states)")
        if "eval_score" in m:
            line += f"  | arena vs {m['eval_opponent']} {m['eval_score']:+.2f} (draws {m['eval_draw_rate']:.2f})"
        line += f"  ({t_play:.1f}s play, {t_train:.1f}s train" + (f", {m['t_eval']:.1f}s eval" if "t_eval" in m else "")
        line += f" | {m['t_elapsed'] / 60:.1f} min)"
        print(line, flush=True)
    if on_iteration is not None:
        on_iteration(m)
