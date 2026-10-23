"""
Asynchronous driver (step 5): every component runs continuously; nothing waits for a phase.

    actors   : play forever with whatever version their server holds; finished games -> ingest queue
    replay   : inserts games on arrival; grants minibatches on the training budget
               (samples consumed <= replay_ratio x positions generated), in rounds across learners
    servers  : pull a newer version from the store at every round boundary
    trainer  : (this process) receive batch, step, publish every ``publish_every`` steps

The trainer never asks whether it may step: its batch request simply takes longer when
nothing is owed, so an idle trainer means the actors are the bottleneck (add actors or lower
the ratio; the metrics say which). On the other side ``max_owed_batches`` pauses generation
when the trainer falls behind, so positions do not leave the window under-trained.

Compared with the synchronous driver three things change, all deliberate: a game in flight
across a publish has leaves answered by two versions (its version stamp records the oldest);
games enter the buffer in arrival order; and steps between publishes follow the budget, not
an iteration formula. ``metrics`` and the ``StatsLog`` of snapshots make all three visible.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

from agents import make_net
from games import make_game
from training.trainer import Trainer
from .actor import ActorConfig, run_actor_process
from .controller import ControllerConfig
from .inference import run_server_process
from .params import ParameterStore
from .replay_buffer import PrefetchSampler, ReplayClient, run_replay_process
from .stats import Snapshot, Stats, StatsLog
from .transport import MPTransport


@dataclass
class AsyncConfig:
    game: str = "tictactoe"
    # search / self-play
    n_simulations: int = 50
    c: float = 1.4
    dirichlet_alpha: float | None = None
    dirichlet_eps: float = 0.25
    temperature_moves: int = 2
    # data
    window_games: int = 200          # replay window, in games
    augment: bool = True
    replay_ratio: float = 4.0        # samples consumed per position generated (serial loop: passes x window)
    min_positions: int = 1000        # the trainer waits for this much data before its first step
    max_owed_batches: int | None = None   # pause generation when the trainer is this many batches behind
    # training
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    value_weight: float = 1.0
    arch: str = "mlp"
    hidden: int = 128
    n_layers: int = 2
    channels: int = 64
    publish_every: int = 50          # gradient steps per published version
    total_steps: int | None = None   # stop after this many steps ...
    max_time: float | None = None    # ... or this many seconds, whichever comes first
    ckpt_every: int = 10             # write the resume bundle every n versions (and at the end)
    # system
    actors: int = 2
    servers: int = 1
    games: int = 16                  # G per actor
    groups: int = 2                  # K per actor
    per_row: bool = False
    prefetch: int = 2
    max_wait: float = 0.002
    max_version_lag: int | None = None
    report_every: float = 1.0
    seed: int = 0
    out_dir: str | None = None
    extra: dict = field(default_factory=dict)

    def actor_config(self) -> ActorConfig:
        return ActorConfig(self.n_simulations, self.c, self.dirichlet_alpha, self.dirichlet_eps,
                           self.temperature_moves, self.games, self.groups)

    def controller_config(self) -> ControllerConfig:
        return ControllerConfig(self.replay_ratio, self.batch_size, self.max_version_lag,
                                self.min_positions, self.max_owed_batches)


class _Runtime:
    """The child processes of one async run; everything handed to a child stays referenced here
    (spawn children open queues and semaphores by name only after importing)."""

    def __init__(self, cfg: AsyncConfig, game, store: ParameterStore, ctx):
        self.cfg, self.store = cfg, store
        self.transport = t = MPTransport(ctx)
        self.eps = eps = [t.actor_endpoint(i, capacity=cfg.groups) for i in range(cfg.actors)]
        self.ingest = ctx.Queue(maxsize=4 * cfg.actors * cfg.games)   # fills only when generation is braked
        self.reports = ctx.Queue()
        self.stop = ctx.Event()              # servers
        self.stop_actors = ctx.Event()       # actors stop first (see close())
        learner_end, self.service_end = ctx.Pipe()
        self.client = ReplayClient(learner_end)
        self.replay = ctx.Process(target=run_replay_process,
                                  args=(game.name, cfg.window_games, cfg.augment, cfg.seed, self.ingest,
                                        [self.service_end], False),
                                  kwargs=dict(controller=cfg.controller_config(), report_queue=self.reports,
                                              report_every=cfg.report_every), name="replay")
        self.servers = [ctx.Process(target=run_server_process, args=(t.server_endpoint(), None, self.stop),
                                    kwargs=dict(max_wait=cfg.max_wait, per_row=cfg.per_row, store=store,
                                                slot=store.register_server(), max_version_lag=cfg.max_version_lag,
                                                report_queue=self.reports, report_every=cfg.report_every,
                                                server_id=j), name=f"server{j}")
                        for j in range(cfg.servers)]
        self.actors = [ctx.Process(target=run_actor_process,
                                   args=(game.name, ep, cfg.actor_config(), cfg.seed * 1000 + i, None, self.ingest),
                                   kwargs=dict(stop_event=self.stop_actors, report_queue=self.reports,
                                               report_every=cfg.report_every), name=f"actor{i}")
                       for i, ep in enumerate(eps)]
        self.procs = [self.replay, *self.servers, *self.actors]
        for p in self.procs:
            p.start()
        self.log = StatsLog()
        self._closing = False
        self._collector = threading.Thread(target=self._collect, daemon=True)
        self._collector.start()

    def _collect(self) -> None:
        while not self._closing:
            self.log.drain(self.reports, timeout=0.2)
        self.log.drain(self.reports)

    def check_alive(self) -> None:
        dead = [p.name for p in self.procs if p.exitcode is not None]
        if dead:
            raise RuntimeError(f"process(es) exited: {dead}")

    def close(self) -> None:
        # Order matters: a child with unflushed queue puts blocks at exit until a reader takes
        # them. Actors first, while the servers still drain the request queue, the replay
        # process the ingest queue and the collector the reports; then the replay service and
        # the servers.
        self.stop_actors.set()
        for p in self.actors:
            p.join(30)
        try:
            self.client.stop()
        except (OSError, EOFError):
            pass
        self.stop.set()
        for p in [self.replay, *self.servers]:
            p.join(30)
        for p in self.procs:
            if p.is_alive():
                p.kill()
        time.sleep(0.2)              # let the last snapshots land
        self._closing = True
        self._collector.join(5)


def _rate(log: StatsLog, kind: str, t0: float, t1: float) -> dict:
    w = log.window_all(kind, t0, t1)
    if not w:
        return {}
    dt, n = w["dt"], w["n"]
    if kind == "actor":
        return {"games_per_s": w["games"] / dt, "positions_per_s": w["positions"] / dt,
                "actor_idle": w["t_wait"] / max(w["t_total"], 1e-9)}
    if kind == "server":
        tot = max(w["t_total"], 1e-9)
        return {"server_idle": w["t_idle"] / tot, "server_io": w["t_io"] / tot, "server_eval": w["t_eval"] / tot,
                "mean_batch": w["states"] / max(w["rounds"], 1), "server_version_lag_wait": w["t_version_lag_wait"] / tot}
    return {}


def train_async(cfg: AsyncConfig, verbose: bool = True, on_cycle: Callable[[dict], None] | None = None):
    """Returns ``(net, metrics, log)``: one metrics row per published version, and the snapshot log."""
    if cfg.total_steps is None and cfg.max_time is None:
        raise ValueError("set total_steps and/or max_time")
    torch.manual_seed(cfg.seed)
    game = make_game(cfg.game)
    net = make_net(game, arch=cfg.arch, hidden=cfg.hidden, n_layers=cfg.n_layers, channels=cfg.channels)
    trainer = Trainer(net, lr=cfg.lr, weight_decay=cfg.weight_decay, batch_size=cfg.batch_size,
                      value_weight=cfg.value_weight, seed=cfg.seed)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    ctx = mp.get_context("spawn")
    store = ParameterStore(out_dir / "params" if out_dir else Path(_tmpdir()) / "params", ctx)
    version, step = 0, 0
    store.publish(net, version, step=0)
    rt = _Runtime(cfg, game, store, ctx)
    tstats = Stats(sections=("wait",), counters=("batches",))   # the trainer: waiting for batches vs stepping
    sampler = PrefetchSampler(rt.client, depth=cfg.prefetch, on_wait=rt.check_alive, stats=tstats)
    metrics: list[dict] = []
    if verbose:
        print(f"{cfg.game}: {net.describe()}, {net.n_params()} params, async: {cfg.actors} actors x G{cfg.games} K{cfg.groups}, "
              f"{cfg.servers} server(s), ratio {cfg.replay_ratio}, window {cfg.window_games} games, "
              f"publish every {cfg.publish_every} steps")

    def checkpoint(info: dict) -> None:
        if not out_dir:
            return
        torch.save({"net": net.state_dict(), "trainer": trainer.state_dict(), "buffer": rt.client.state(),
                    "version": version, "step": step, "controller": info, "config": asdict(cfg)},
                   out_dir / "resume.pt")

    t_start = time.time()                 # wall-clock stamps (t_start, t0, t1) align with the children's snapshots
    try:
        with tstats.run():
            while True:
                t0 = time.time()
                s0 = tstats.snapshot()
                sampler.plan(cfg.publish_every)
                losses = trainer.train(sampler, steps=cfg.publish_every)
                step += cfg.publish_every
                version += 1
                store.publish(net, version, step=step)
                info = rt.client.published(version)
                t1 = time.time()
                s1 = tstats.snapshot()
                rt.log.add(Snapshot("trainer", 0, t1, {"steps": step, "version": version, **s1}))
                m = {"version": version, "step": step, "elapsed": t1 - t_start, "t_cycle": s1["t_total"] - s0["t_total"],
                     "trainer_idle": (s1["t_wait"] - s0["t_wait"]) / (s1["t_total"] - s0["t_total"]),
                     **{k: losses[k] for k in ("loss_policy", "loss_value", "loss")},
                     **{k: v for k, v in info.items() if isinstance(v, (int, float))},
                     **_rate(rt.log, "actor", t0, t1), **_rate(rt.log, "server", t0, t1)}
                metrics.append(m)
                if out_dir:
                    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
                if verbose:
                    print(f"v{version:4d} step {step:6d} {m['elapsed']:6.0f}s  loss p {m['loss_policy']:.3f} v {m['loss_value']:.3f}  "
                          f"buf {m.get('positions', 0):6d}  owed {m.get('samples_owed', 0):8.0f}  "
                          f"age {m.get('sampled_age_mean', 0):4.1f}  trainer idle {m['trainer_idle']:.0%}  "
                          f"{m.get('games_per_s', 0):5.2f} games/s  actor idle {m.get('actor_idle', 0):.0%}  "
                          f"server idle {m.get('server_idle', 0):.0%}")
                if on_cycle:
                    on_cycle(m)
                if version % cfg.ckpt_every == 0:
                    checkpoint(info)
                if (cfg.total_steps is not None and step >= cfg.total_steps) or \
                   (cfg.max_time is not None and t1 - t_start >= cfg.max_time):
                    break
        checkpoint(info)
    finally:
        rt.close()
        if out_dir:
            rt.log.dump(out_dir / "snapshots.jsonl")
    return net, metrics, rt.log


def _tmpdir() -> str:
    import tempfile
    return tempfile.mkdtemp(prefix="async_az_")
