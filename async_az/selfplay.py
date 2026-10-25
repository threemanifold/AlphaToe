"""
One self-play game as a coroutine (step 3 of the async design).

Same rules as ``training.selfplay.play_selfplay_game`` (the serial reference): Dirichlet
noise at the root every move, the first ``temperature_moves`` plies sampled from the visit
distribution, policy target = raw visit distribution, value target z = outcome * player,
subtree reuse between moves. The difference is only *who evaluates the leaves*: this
generator yields each leaf ``State`` and is resumed with ``(priors, value, version)``; the
actor answers from the inference server. Returns a :class:`GameRecord`.

Three layers of generators: simulation (``MCTS._simulate``) inside search (``MCTS.search``)
inside game (this). The actor only ever sees the outermost one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator

import numpy as np

from agents.mcts import MCTS, Node
from games.base import Game, State
from training.buffer import Sample


@dataclass
class GameRecord:
    samples: list[Sample]       # one per position, value already stamped with z = outcome * player
    outcome: int                # from X's view
    versions: np.ndarray        # (n_positions,) weight version behind each position's search: the oldest
                                #   answer it used, or the game's last version if it needed none (terminal leaves)
    seed: int
    n_requests: int             # leaf evaluations this game asked for
    index: int = -1             # game index given by the actor (the sync driver inserts games in this order)


def game_seed(actor_seed: int, game_index: int) -> int:
    """The rng seed of the ``game_index``-th game of an actor (so the serial reference can
    replay exactly the same game)."""
    return int(np.random.SeedSequence([actor_seed, game_index]).generate_state(1)[0])


def selfplay_game(game: Game, n_simulations: int = 100, c: float = 1.4,
                  dirichlet_alpha: float | None = None, dirichlet_eps: float = 0.25,
                  temperature_moves: int = 2, seed: int | None = None,
                  ) -> Generator[State, tuple[np.ndarray, float, int], GameRecord]:
    if dirichlet_alpha is None:
        dirichlet_alpha = 10.0 / game.action_size
    search = MCTS(game, evaluator=None, rule="puct", c=c, dirichlet_alpha=dirichlet_alpha,
                  dirichlet_eps=dirichlet_eps, seed=seed)
    state = game.initial_state()
    root = Node(state, 1.0)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    versions: list[int] = []
    ply, n_requests, last_version = 0, 0, -1
    while not state.is_terminal:
        # drive the search coroutine by hand so the version of every answer is seen here
        gen = search.search(root, n_simulations)
        v_min = None
        try:
            req = next(gen)
            while True:
                priors, value, version = yield req
                n_requests += 1
                v_min = version if v_min is None else min(v_min, version)
                last_version = version
                req = gen.send((priors, value))
        except StopIteration:
            pass
        info = search.root_info(root)
        records.append((game.encode(state), info["policy"], game.legal_mask(state), state.player))
        versions.append(last_version if v_min is None else v_min)
        action = search.choose(root, temperature=1.0 if ply < temperature_moves else 0.0)
        root = search.child(root, action)   # reuse the subtree
        state = root.state
        ply += 1
    outcome = int(state.outcome)
    samples = [Sample(obs, pol, mask, float(outcome * player)) for obs, pol, mask, player in records]
    return GameRecord(samples, outcome, np.array(versions, dtype=np.int64), seed if seed is not None else -1, n_requests)
