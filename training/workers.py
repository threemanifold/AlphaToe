"""
Process-pool tasks for self-play and arena games.

Each task is a pure function of (checkpoint path, weights version, config, game
index, seed), so games can be scheduled in any order and the result is identical
to a serial run. A worker keeps one network in memory and reloads the checkpoint
only when the weights version changes (one file read per worker per iteration).
Workers run torch single-threaded; parallelism comes from the number of processes.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

_CACHE: dict = {"version": None, "net": None, "path": None}


def init_worker() -> None:
    import torch
    torch.set_num_threads(1)


def make_pool(workers: int | None) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers or os.cpu_count(), initializer=init_worker)


def cached_net(path: str, version):
    if _CACHE["version"] != version or _CACHE["path"] != path:
        from agents.network import PolicyValueNet
        _CACHE.update(version=version, path=path, net=PolicyValueNet.load(path))
    return _CACHE["net"]


def selfplay_task(game_name: str, path: str, version, sp_kwargs: dict, game_index: int, seed: int,
                  want_states: bool):
    """-> (game_index, samples, outcome, states-or-None)."""
    from games import make_game
    from .selfplay import play_selfplay_game
    game = make_game(game_name)
    samples, outcome, history = play_selfplay_game(game, cached_net(path, version), seed=seed, **sp_kwargs)
    states = [st for st, _, _ in history] if want_states else None
    return game_index, samples, outcome, states


def arena_game(game, net, n_simulations: int, opponent: str, opp_sims: int, opp_rollouts: int,
               game_index: int, seed: int) -> int:
    """One arena game, AZ agent vs a fixed opponent; even indices: AZ is X.
    Returns the outcome from the AZ agent's view."""
    from agents import AlphaZeroAgent, MCTSAgent, MinimaxAgent, RandomAgent, play_game
    az = AlphaZeroAgent(net, n_simulations, seed=seed)
    if opponent == "minimax":
        opp = MinimaxAgent(seed=seed + 1000)
    elif opponent == "mcts":
        opp = MCTSAgent(opp_sims, n_rollouts=opp_rollouts, seed=seed + 1000)
    elif opponent == "random":
        opp = RandomAgent(seed=seed + 1000)
    else:
        raise ValueError(f"unknown arena opponent {opponent!r}")
    if game_index % 2 == 0:
        outcome, _ = play_game(game, {1: az, -1: opp})
        return int(outcome)
    outcome, _ = play_game(game, {1: opp, -1: az})
    return int(-outcome)


def arena_task(game_name: str, path: str, version, n_simulations: int, opponent: str, opp_sims: int,
               opp_rollouts: int, game_index: int, seed: int) -> int:
    from games import make_game
    return arena_game(make_game(game_name), cached_net(path, version), n_simulations, opponent, opp_sims,
                      opp_rollouts, game_index, seed)
