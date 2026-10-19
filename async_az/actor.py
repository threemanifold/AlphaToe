"""
Actor (step 3): one process, G concurrent self-play games, one transport endpoint.

The actor is the evaluator of its games: it collects the leaf states its game coroutines
are waiting on, posts them as batches, and feeds the answers back. It never selects,
expands, backs up or chooses a move; all of that is inside the generators.

Pipelining: the G game slots are split into ``groups`` groups (K). Each group posts one
request at a time, so up to K requests are in flight; while the actor absorbs one group's
answer and advances those games, the server is already working on the other groups'
requests. ``groups = 1`` is the simplest loop (post, wait, advance) and hides latency only
across actors, not within one.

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
from .stats import Reporter, counters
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
        self._next_game = 0                 # games started over the actor's life (default seeding)
        self._run_games: list[tuple[int, int]] | None = None
        self._run_started = 0
        self._t0: float | None = None

    def snapshot(self) -> dict:
        """Cumulative counters, with the running time of the current ``run`` included."""
        d = counters(self.stats)
        if self._t0 is not None:
            d["t_total"] += time.time() - self._t0
        return d

    def _new_game(self) -> tuple[GameGen, State, int]:
        """Next game of the current run: ``(generator, first pending state, game index)``."""
        if self._run_games is not None:
            index, seed = self._run_games[self._run_started]
        else:
            index = self._next_game
            seed = game_seed(self.seed, index)
        self._next_game += 1
        self._run_started += 1
        gen = selfplay_game(self.game, self.cfg.n_simulations, self.cfg.c, self.cfg.dirichlet_alpha,
                            self.cfg.dirichlet_eps, self.cfg.temperature_moves, seed=seed)
        return gen, next(gen), index  # a game's first request is always the root evaluation

    def run(self, n_games: int | None = None, stop: Callable[[], bool] | None = None,
            on_block: Callable[[], None] | None = None,
            games: list[tuple[int, int]] | None = None, reporter: Reporter | None = None) -> ActorStats:
        """Play until ``n_games`` finished (or ``stop()`` is true). Finished games go to ``sink``.

        ``games``: explicit ``(index, seed)`` pairs to play instead of the actor's own seeding
        (the sync driver hands out the serial loop's seeds this way). ``on_block`` is called
        whenever the actor is about to block on its inbox; a single-process setup passes the
        inference server's ``step`` here so the server runs exactly when the actor cannot.
        ``stop()`` is checked at the top of every loop: a true value abandons the games in
        flight (they are not recorded). ``reporter`` emits a snapshot every period; the inbox
        wait is bounded by that period so a stalled actor still reports."""
        cfg, ep, st = self.cfg, self.ep, self.stats
        self._t0 = t0 = time.time()
        rep = reporter or Reporter(None, "actor", ep.actor_id)
        self._run_games, self._run_started = games, 0
        n_games = len(games) if games is not None else n_games
        n_slots = cfg.games if n_games is None else min(cfg.games, n_games)
        # slot -> (generator, pending state, game index); group g owns slots g, g+groups, ...
        gens: dict[int, GameGen] = {}
        pending: dict[int, State] = {}
        index: dict[int, int] = {}
        for s in range(n_slots):
            gens[s], pending[s], index[s] = self._new_game()
        in_flight: dict[int, list[int]] = {}   # request_id -> slots in that batch
        busy: set[int] = set()                 # slots whose state is out on a request
        groups = list(range(min(cfg.groups, n_slots)))

        def post(g: int) -> None:
            """Send group ``g``'s pending states as one request (no-op if none is free)."""
            slots = [s for s in sorted(pending) if s % cfg.groups == g and s not in busy]
            if not slots:
                return
            obs = np.stack([self.game.encode(pending[s]) for s in slots])
            mask = np.stack([self.game.legal_mask(pending[s]) for s in slots])
            rid = ep.post(obs, mask)
            in_flight[rid] = slots
            busy.update(slots)
            st.requests += 1
            st.states += len(slots)

        # After posting, every live slot is out on a request, so there is nothing to advance until
        # an answer arrives: block for the first one and absorb everything that came. The overlap
        # that hides latency is between absorbing one group's answer here and the server working
        # on the other groups' requests meanwhile.
        while gens:
            rep.maybe(self.snapshot)
            if stop is not None and stop():
                break
            for g in groups:
                post(g)
            if not in_flight:   # unreachable while games are alive (every live slot is busy or just posted);
                break           # guards against spinning forever if that invariant ever breaks
            if on_block is not None:
                on_block()
            t = time.time()
            responses = ep.wait(timeout=rep.every if rep.enabled else None)
            st.t_wait += time.time() - t
            for r in responses:
                self._absorb(r, in_flight.pop(r.request_id), gens, pending, index, busy, n_games, stop)
        st.t_total += time.time() - t0
        self._t0 = None
        self._run_games = None
        rep.final(self.snapshot)
        return st

    def _absorb(self, r: Response, slots: list[int], gens: dict[int, GameGen], pending: dict[int, State],
                index: dict[int, int], busy: set[int], n_games: int | None,
                stop: Callable[[], bool] | None) -> None:
        """Feed one response into the games of ``slots``; finished games go to the sink and are replaced."""
        st = self.stats
        for k, s in enumerate(slots):
            busy.discard(s)
            try:
                pending[s] = gens[s].send((r.priors[k], float(r.values[k]), r.version))
            except StopIteration as done:
                rec: GameRecord = done.value
                rec.index = index[s]
                st.games += 1
                st.positions += len(rec.samples)
                st.versions.append(int(rec.versions.max()))
                self.sink(rec)
                more = (n_games is None or self._run_started < n_games) and not (stop and stop())
                if more:
                    gens[s], pending[s], index[s] = self._new_game()
                else:
                    del gens[s], pending[s], index[s]


def run_actor_process(game_name: str, endpoint: ActorEndpoint, config: ActorConfig, seed: int,
                      n_games: int | None, sink_queue, stats_queue=None, cmd_queue=None,
                      stop_event=None, report_queue=None, report_every: float = 1.0):
    """Process entry point: finished ``GameRecord``s go to ``sink_queue``.

    Without ``cmd_queue``: one run of ``n_games`` (``None`` = until ``stop_event``), stats at
    the end. With ``cmd_queue``: a persistent actor serving commands until ``("stop",)``:
    ``("play", [(index, seed), ...])`` plays exactly those games, ``("run", n)`` plays ``n`` of
    its own; stats are reported after each command as ``(actor_id, ActorStats)``.
    ``report_queue``: periodic ``Snapshot``s (see ``stats.py``)."""
    import torch
    torch.set_num_threads(1)
    from games import make_game
    actor = Actor(make_game(game_name), endpoint, config, seed, sink_queue.put)
    rep = Reporter(report_queue, "actor", endpoint.actor_id, report_every)
    stop = stop_event.is_set if stop_event is not None else None
    if cmd_queue is None:
        stats = actor.run(n_games, stop=stop, reporter=rep)
        if stats_queue is not None:
            stats_queue.put((endpoint.actor_id, stats))
        return
    while True:
        cmd, *args = cmd_queue.get()
        if cmd == "stop":
            break
        if cmd == "play":
            stats = actor.run(games=args[0])
        elif cmd == "run":
            stats = actor.run(n_games=args[0])
        else:
            raise ValueError(f"unknown actor command {cmd!r}")
        if stats_queue is not None:
            stats_queue.put((endpoint.actor_id, stats))
