"""
Synchronous driver (step 4): the serial AlphaZero loop rebuilt from the async components.

    for it in 1..iterations:
        actors play games_per_iter games with version v        (phase 1: generation)
        buffer <- those games, in game-index order
        trainer trains the serial loop's step count             (phase 2: training)
        publish v+1; servers reload before the next phase

Two modes behind one function:

* ``mode="local"``: one process. One actor, an in-process inference server that shares the
  trainer's network object (so a publish is just a version bump), the buffer object sampled
  by the trainer directly.
* ``mode="mp"``: actors, inference servers and the replay service in their own processes,
  the learner in this one; weights move through the ``ParameterStore``, minibatches through
  the replay pipe with prefetch.

Both reproduce ``training.loop.train`` bit for bit for the same ``TrainConfig`` (same seeds
=> same games, same minibatches, same weights) when the server evaluates one state per
forward pass (``per_row=True``); ``tests/test_sync_loop.py`` checks it. With batched
evaluation the games differ at the 1e-7 level and the loop is otherwise the same.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from agents import make_net
from agents.network import default_norm
from games import make_game
from training.loop import TrainConfig
from training.trainer import Trainer
from .actor import Actor, ActorConfig, run_actor_process
from .controller import Controller
from .inference import InferenceServer, run_server_process
from .params import ParameterStore
from .channel import channel_pair
from .replay_buffer import GameReplayBuffer, PrefetchSampler, ReplayClient, _fresh_arrays, run_replay_process
from .payload import Payload
from .transport import LocalTransport, make_transport


@dataclass
class SyncConfig:
    """``TrainConfig``'s training/search fields plus the async system's own knobs."""
    game: str = "tictactoe"
    iterations: int = 10
    games_per_iter: int = 20
    n_simulations: int = 50
    c: float = 1.4
    dirichlet_alpha: float | None = None
    dirichlet_eps: float = 0.25
    temperature_moves: int = 2
    window: int = 10                 # in iterations, as in TrainConfig (window x games_per_iter games)
    augment: bool = True
    passes: float = 0.5
    min_steps: int = 20
    steps: int | None = None
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    value_weight: float = 1.0
    arch: str = "mlp"
    hidden: int = 128
    n_layers: int = 2
    channels: int = 64
    norm: str | None = None
    seed: int = 0
    # async system knobs
    games: int = 8                   # G: concurrent games per actor
    groups: int = 2                  # K: requests in flight per actor
    actors: int = 1                  # mp mode
    servers: int = 1                 # mp mode
    transport: str = "queue"         # mp mode: "queue", "socket" or "slots" (see transport.py)
    per_row: bool = False            # one state per forward pass (exact parity with the serial loop)
    prefetch: int = 2                # minibatch requests in flight (mp mode)
    max_wait: float = 0.002
    out_dir: str | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.norm = default_norm(self.arch, self.norm)   # saved runs compare the resolved value on resume

    @classmethod
    def from_train_config(cls, tc: TrainConfig, **over) -> "SyncConfig":
        shared = {k: getattr(tc, k) for k in cls.__dataclass_fields__ if hasattr(tc, k) and k != "extra"}
        return cls(**{**shared, **over})

    def actor_config(self) -> ActorConfig:
        return ActorConfig(self.n_simulations, self.c, self.dirichlet_alpha, self.dirichlet_eps,
                           self.temperature_moves, self.games, self.groups)


def _heldout(trainer: Trainer, fresh: dict) -> dict:
    return trainer.evaluate(fresh["obs"], fresh["policy"], fresh["mask"], fresh["z"])


def _metrics(it, fresh, info, steps, losses, heldout, t_play, t_train, version) -> dict:
    pols = fresh["policy"]
    outcomes = fresh["outcomes"]
    return {"iteration": it, "version": version, "n_samples": int(len(fresh["z"])), "buffer_size": info["positions"],
            "buffer_games": info["games"], "steps": steps,
            "passes_per_position": losses["samples_seen"] / max(info["positions"], 1), **heldout,
            "selfplay_draw_rate": float(np.mean(outcomes == 0)), "selfplay_x_win_rate": float(np.mean(outcomes == 1)),
            "game_length": float(len(fresh["z"]) / len(outcomes)),
            "target_entropy": float(-(pols * np.log(np.where(pols > 0, pols, 1.0))).sum(-1).mean()),
            "window_age_mean": info.get("window_age_mean", 0.0), "sampled_age_mean": info.get("sampled_age_mean", 0.0),
            "t_selfplay": t_play, "t_train": t_train, **losses}


def train_sync(cfg: SyncConfig, mode: str = "local", verbose: bool = True,
               on_iteration: Callable[[dict], None] | None = None):
    """Returns ``(net, metrics, buffer_state)``."""
    if mode not in ("local", "mp"):
        raise ValueError(mode)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)                 # game seeds, drawn exactly as training.loop does
    game = make_game(cfg.game)
    net = make_net(game, arch=cfg.arch, hidden=cfg.hidden, n_layers=cfg.n_layers, channels=cfg.channels, norm=cfg.norm)
    trainer = Trainer(net, lr=cfg.lr, weight_decay=cfg.weight_decay, batch_size=cfg.batch_size,
                      value_weight=cfg.value_weight, seed=cfg.seed)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    ctx = mp.get_context("spawn")
    store = ParameterStore(out_dir / "params" if out_dir else Path(_tmpdir()) / "params", ctx)
    version = 0
    store.publish(net, version, iteration=0)
    window_games = cfg.window * cfg.games_per_iter
    metrics: list[dict] = []
    runtime = _Local(cfg, game, net, trainer, store) if mode == "local" else _MP(cfg, game, store, ctx)
    if verbose:
        print(f"{cfg.game}: {net.describe()}, {net.n_params()} params, {cfg.iterations} iterations x "
              f"{cfg.games_per_iter} games x {cfg.n_simulations} sims, mode={mode} G={cfg.games} K={cfg.groups}")
    try:
        for it in range(1, cfg.iterations + 1):
            t0 = time.perf_counter()
            seeds = [int(rng.integers(2**31)) for _ in range(cfg.games_per_iter)]
            runtime.wait_servers(version)
            fresh = runtime.play(list(enumerate(seeds)))      # phase 1; games enter the buffer in index order
            t_play = time.perf_counter() - t0
            heldout = _heldout(trainer, fresh)                 # fresh games are a test set for the current net
            info = runtime.info(version)
            steps = Controller.sync_steps(info["positions"], cfg.passes, cfg.batch_size, cfg.min_steps, cfg.steps)
            losses = trainer.train(runtime.sampler(steps), steps=steps)   # phase 2
            version += 1
            store.publish(net, version, iteration=it)
            runtime.published(version)
            t_train = time.perf_counter() - t0 - t_play
            info = runtime.info(version)
            m = _metrics(it, fresh, info, steps, losses, heldout, t_play, t_train, version)
            metrics.append(m)
            if out_dir:
                (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
            if verbose:
                print(f"it {it:3d}  buf {m['buffer_size']:6d} ({steps} steps)  loss p {m['loss_policy']:.3f} "
                      f"v {m['loss_value']:.3f}  held-out p {m['heldout_loss_policy']:.3f} v {m['heldout_loss_value']:.3f}  "
                      f"draws {m['selfplay_draw_rate']:.2f}  age {m['window_age_mean']:.1f}  "
                      f"{t_play:.1f}s+{t_train:.1f}s")
            if on_iteration:
                on_iteration(m)
        buffer_state = runtime.state()
    finally:
        runtime.close()
    return net, metrics, buffer_state


def _tmpdir() -> str:
    import tempfile
    return tempfile.mkdtemp(prefix="async_az_")


# ====================================================================== runtimes
class _Local:
    """Everything in this process: the server shares the trainer's network object."""

    def __init__(self, cfg: SyncConfig, game, net, trainer, store):
        self.cfg, self.trainer = cfg, trainer
        self.buffer = GameReplayBuffer(game, window=cfg.window * cfg.games_per_iter, augment=cfg.augment)
        t = LocalTransport()
        ep = t.actor_endpoint(0, capacity=cfg.groups)
        self.server = InferenceServer(t.server_endpoint(), net, version=0, max_wait=0.0, per_row=cfg.per_row)
        self.records: list = []
        self.actor = Actor(game, ep, cfg.actor_config(), seed=cfg.seed, sink=self.records.append)

    def wait_servers(self, version: int) -> None:
        pass

    def play(self, games: list[tuple[int, int]]) -> dict:
        self.records.clear()
        self.actor.run(games=games, on_block=self.server.step)
        recs = sorted(self.records, key=lambda r: r.index)
        for r in recs:
            self.buffer.add_game(r)
        return _fresh_arrays(recs)

    def info(self, version: int) -> dict:
        return self.buffer.lag_stats(version)

    def sampler(self, steps: int):
        return self.buffer

    def published(self, version: int) -> None:
        self.server.version = version        # same network object: nothing to load

    def state(self) -> dict:
        return self.buffer.state()

    def close(self) -> None:
        pass


class _MP:
    """Actors, servers and the replay service as processes; the learner is this process."""

    def __init__(self, cfg: SyncConfig, game, store: ParameterStore, ctx):
        self.cfg, self.store = cfg, store
        # Everything handed to a child is kept on self: spawn children rebuild queues and
        # semaphores by name only after they have imported, and Process.start() drops the
        # parent's own references to the arguments, so a local that goes out of scope here
        # would be unlinked before the child can open it.
        self.transport = t = make_transport(cfg.transport, ctx, cfg.servers,
                                            payload=Payload.for_game(game, -(-cfg.games // cfg.groups)))
        self.cmd_queues = [ctx.Queue() for _ in range(cfg.actors)]
        self.stats_queue, self.ingest, self.stop = ctx.Queue(), ctx.Queue(), ctx.Event()
        self.eps = eps = [t.actor_endpoint(i, capacity=cfg.groups) for i in range(cfg.actors)]
        learner_end, service_end = channel_pair(ctx)
        self.client = ReplayClient(learner_end)
        self.replay = ctx.Process(target=run_replay_process,
                                  args=(game.name, cfg.window * cfg.games_per_iter, cfg.augment, cfg.seed,
                                        self.ingest, [service_end], True))
        self.servers = [ctx.Process(target=run_server_process, args=(t.server_endpoint(j), None, self.stop),
                                    kwargs=dict(max_wait=cfg.max_wait, per_row=cfg.per_row, store=store,
                                                slot=store.register_server()))
                        for j in range(cfg.servers)]
        self.actors = [ctx.Process(target=run_actor_process,
                                   args=(game.name, ep, cfg.actor_config(), cfg.seed * 1000 + i, None, self.ingest,
                                         self.stats_queue, self.cmd_queues[i]))
                       for i, ep in enumerate(eps)]
        for p in [self.replay, *self.servers, *self.actors]:
            p.start()
        self.actor_stats: dict = {}

    def wait_servers(self, version: int) -> None:
        if not self.store.wait_servers(version):
            raise RuntimeError(f"servers did not load version {version}: {self.store.servers_loaded()}")

    def play(self, games: list[tuple[int, int]]) -> dict:
        A = self.cfg.actors
        for i, q in enumerate(self.cmd_queues):
            q.put(("play", games[i::A]))
        for _ in range(A):
            aid, st = self.stats_queue.get()
            self.actor_stats[aid] = st
        return self.client.commit(len(games))

    def info(self, version: int) -> dict:
        return self.client.info(version)

    def sampler(self, steps: int):
        s = PrefetchSampler(self.client, depth=self.cfg.prefetch)
        s.plan(steps)
        return s

    def published(self, version: int) -> None:
        pass                                  # servers pull from the store; wait_servers() gates the next phase

    def state(self) -> dict:
        return self.client.state()

    def close(self) -> None:
        for q in self.cmd_queues:
            q.put(("stop",))
        self.stop.set()
        self.client.stop()
        for p in [*self.actors, *self.servers, self.replay]:
            p.join(30)
        for p in [*self.actors, *self.servers, self.replay]:
            if p.is_alive():
                p.kill()
