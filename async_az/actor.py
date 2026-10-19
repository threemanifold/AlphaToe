"""
Actor (step 3): one process, G concurrent self-play games, one transport endpoint.

The actor is the evaluator of its games: it collects the leaf states its game coroutines
are waiting on, posts them as batches, and feeds the answers back. It never selects,
expands, backs up or chooses a move; all of that is inside the generators.

Pipelining: the G game slots are split into ``groups`` groups. Each group posts one request
per round, so up to ``groups`` requests are in flight, and the actor advances one group's
games while the server works on another's. ``groups = 1`` is the simplest loop (post, wait,
advance) and hides latency only across actors, not within one.

Seeding: game ``j`` of an actor uses ``game_seed(actor_seed, j)``; group membership does not
affect any game's randomness, so results are identical for any ``games``/``groups`` split
and equal to the serial reference game by game.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Generator

import numpy as np

from games.base import Game, State
from .selfplay import GameRecord, game_seed, selfplay_game
from .transport import ActorEndpoint, Response


# a self-play game coroutine: yields the state to evaluate, resumed with (priors, value, version)
GameGen = Generator[State, tuple[np.ndarray, float, int], GameRecord]


@dataclass
class ActorConfig:
    n_simulations: int = 100
    c: float = 1.4
    dirichlet_alpha: float | None = None
    dirichlet_eps: float = 0.25
    temperature_moves: int = 2
    games: int = 8          # G: concurrent games per actor
    groups: int = 2         # requests in flight (G games split into this many batches)


@dataclass
class ActorStats:
    games: int = 0
    positions: int = 0
    requests: int = 0
    states: int = 0
    t_total: float = 0.0
    t_wait: float = 0.0     # blocked on the inbox with nothing to advance
    versions: list[int] = field(default_factory=list)

    @property
    def idle_fraction(self) -> float:
        return self.t_wait / self.t_total if self.t_total else 0.0


class Actor:
    def __init__(self, game: Game, endpoint: ActorEndpoint, config: ActorConfig, seed: int,
                 sink: Callable[[GameRecord], None]):
        self.game, self.ep, self.cfg, self.seed, self.sink = game, endpoint, config, seed, sink
        self.stats = ActorStats()
        self._next_game = 0

    def _new_game(self) -> tuple[GameGen, State]:
        j = self._next_game
        self._next_game += 1
        gen = selfplay_game(self.game, self.cfg.n_simulations, self.cfg.c, self.cfg.dirichlet_alpha,
                            self.cfg.dirichlet_eps, self.cfg.temperature_moves, seed=game_seed(self.seed, j))
        return gen, next(gen)  # a game's first request is always the root evaluation

    def run(self, n_games: int | None = None, stop: Callable[[], bool] | None = None) -> ActorStats:
        """Play until ``n_games`` finished (or ``stop()`` is true). Finished games go to ``sink``."""
        cfg, ep, st = self.cfg, self.ep, self.stats
        t0 = time.time()
        n_slots = cfg.games if n_games is None else min(cfg.games, n_games)
        # slot -> (generator, pending state); group g owns slots g, g+groups, ...
        gens: dict[int, GameGen] = {}
        pending: dict[int, State] = {}
        for s in range(n_slots):
            gens[s], pending[s] = self._new_game()
        in_flight: dict[int, list[int]] = {}   # request_id -> slots in that batch
        waiting: set[int] = set()              # groups with a request out
        groups = list(range(min(cfg.groups, n_slots)))

        def post(g: int) -> None:
            """Send group ``g``'s pending states as one request (no-op if every slot is busy)."""
            slots = [s for s in sorted(pending) if s % cfg.groups == g and s not in busy]
            if not slots:
                return
            obs = np.stack([self.game.encode(pending[s]) for s in slots])
            mask = np.stack([self.game.legal_mask(pending[s]) for s in slots])
            rid = ep.post(obs, mask)
            in_flight[rid] = slots
            waiting.add(g)
            busy.update(slots)
            st.requests += 1
            st.states += len(slots)

        busy: set[int] = set()
        while gens:
            for g in groups:
                if g not in waiting:
                    post(g)
            if not in_flight:   # unreachable while games are alive (every live slot is busy or just posted);
                break           # guards against spinning forever if that invariant ever breaks
            if len(waiting) == len(groups):      # nothing to advance: block
                t = time.time()
                responses = ep.wait(timeout=None)
                st.t_wait += time.time() - t
            else:
                responses = ep.drain()
            for r in responses:
                self._absorb(r, in_flight.pop(r.request_id), gens, pending, busy, n_games, stop)
            waiting = {g for g in groups if any(s % cfg.groups == g for rid in in_flight for s in in_flight[rid])}
        st.t_total += time.time() - t0
        return st

    def _absorb(self, r: Response, slots: list[int], gens: dict[int, GameGen], pending: dict[int, State],
                busy: set[int], n_games: int | None, stop: Callable[[], bool] | None) -> None:
        """Feed one response into the games of ``slots``; finished games go to the sink and are replaced."""
        st = self.stats
        for k, s in enumerate(slots):
            busy.discard(s)
            try:
                pending[s] = gens[s].send((r.priors[k], float(r.values[k]), r.version))
            except StopIteration as done:
                rec: GameRecord = done.value
                st.games += 1
                st.positions += len(rec.samples)
                st.versions.append(int(rec.versions.max()))
                self.sink(rec)
                more = (n_games is None or self._next_game < n_games) and not (stop and stop())
                if more:
                    gens[s], pending[s] = self._new_game()
                else:
                    del gens[s], pending[s]


def run_actor_process(game_name: str, endpoint: ActorEndpoint, config: ActorConfig, seed: int,
                      n_games: int | None, sink_queue, stats_queue=None):
    """Process entry point: finished ``GameRecord``s go to ``sink_queue``; stats at the end."""
    import torch
    torch.set_num_threads(1)
    from games import make_game
    actor = Actor(make_game(game_name), endpoint, config, seed, sink_queue.put)
    stats = actor.run(n_games)
    if stats_queue is not None:
        stats_queue.put((endpoint.actor_id, stats))
