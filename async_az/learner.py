"""
Learner process (step 7): receive minibatches, step, publish, checkpoint.

One process per rank; the strategy (``parallel.py``) says how the ranks share the model. The
loop is the cycle the driver used to run itself: plan ``publish_every`` batches, train, publish
the new version (publisher only), tell the replay process, report. The learner never asks
whether it may step: its batch request takes longer when nothing is owed (see
``replay_buffer.py``), and ``t_wait`` of its ``Stats`` is that time.

Everything the driver needs travels on the reports queue, in order: the learner's snapshots
(kind ``trainer``, id = rank) and, from the publisher, ``("ready", ...)`` once version 0 is in
the store and ``("cycle", ...)`` after every publish with losses, the replay info and the
cycle's edges. The driver stops the learner with ``stop_event`` (checked while waiting for a
batch and at cycle boundaries); the publisher stops the run on ``total_steps`` / ``max_time``,
and every rank agrees on that through the strategy before leaving.

A checkpoint is a directory, written whole: ``model/`` by the strategy (weights, optimizer),
``run.json`` (version, step, controller counters, config) and ``buffer.pt`` (the replay window)
by the publisher. The directory layout is what resume and distributed checkpoints build on.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from agents import make_net
from games import make_game
from training.trainer import Trainer
from .parallel import make_strategy
from .replay_buffer import PrefetchSampler, ReplayClient
from .stats import Reporter, Snapshot, Stats, hello

CHECKPOINT = "checkpoint"


class _Stopped(Exception):
    """Raised inside the sampler's wait when the driver sets the stop event."""


def write_checkpoint(out_dir: Path, strategy, trainer, run: dict, buffer_state: dict | None) -> Path:
    """Write ``out_dir/checkpoint`` whole: build it beside, then swap the old one out."""
    final, tmp, old = out_dir / CHECKPOINT, out_dir / (CHECKPOINT + ".tmp"), out_dir / (CHECKPOINT + ".old")
    for d in (tmp, old):
        shutil.rmtree(d, ignore_errors=True)
    strategy.save(tmp / "model", trainer)
    (tmp / "run.json").write_text(json.dumps(run, indent=1, default=str))
    if buffer_state is not None:
        torch.save(buffer_state, tmp / "buffer.pt")
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)
    return final


def run_learner_process(rank: int, world: int, cfg, store, conn, reports, stop_event, device: str = "cpu",
                        init: str | None = None, t_start: float | None = None, finish_event=None,
                        resume=None):
    """Process entry point. ``cfg`` is the run's ``AsyncConfig``; ``conn`` this rank's replay pipe
    (``None`` for a rank that holds none); ``reports`` the driver's queue; ``init`` the process
    group's rendezvous (``world > 1``); ``t_start`` the run's wall-clock start (``max_time``
    counts from it). Each rank trains on its share of the global batch (``local_batch``) and
    the reported losses are averaged over the ranks.

    Two ways to end: ``stop_event`` is the hard stop (checked while waiting for a batch too; the
    learner leaves at once, no checkpoint), ``finish_event`` the graceful one (checked at the
    cycle boundary only: the current cycle completes, then publish, checkpoint and the final
    cycle message, exactly as when ``total_steps`` / ``max_time`` run out).

    ``resume`` (a ``Resume``, see ``async_loop.py``): every rank loads the checkpoint's model and
    optimizer and continues at its version and step; the publisher publishes those weights as
    that version (the driver has truncated the store to just below it)."""
    if cfg.learner_threads is not None:
        torch.set_num_threads(cfg.learner_threads)
    torch.manual_seed(cfg.seed)                   # the same initial weights on every rank
    game = make_game(cfg.game)
    net = make_net(game, arch=cfg.arch, hidden=cfg.hidden, n_layers=cfg.n_layers, channels=cfg.channels, norm=cfg.norm)
    strategy = make_strategy(cfg.strategy or ("single" if world == 1 else "ddp"), backend=cfg.backend)
    strategy.setup(rank, world, device, init)
    trainer = Trainer(strategy.wrap(net), lr=cfg.lr, weight_decay=cfg.weight_decay,
                      batch_size=strategy.local_batch(cfg.batch_size), value_weight=cfg.value_weight, seed=cfg.seed,
                      bf16=cfg.bf16)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else None
    version, step, resumes = 0, 0, 0
    if resume is not None:
        strategy.load(resume.dir / "model", trainer)
        version, step, resumes = resume.version, resume.step, resume.resumes + 1
    reports.put(hello("learner", rank, strategy.device))
    if strategy.is_publisher:
        strategy.publish(store, version, step=step)
        reports.put(("ready", rank, {"describe": net.describe(), "n_params": net.n_params()}))

    stats = Stats(sections=("wait",), counters=("batches",))    # waiting for batches vs stepping
    rep = Reporter(reports, "trainer", rank, cfg.report_every)

    def snap() -> dict:
        return {"steps": step, "version": version, **stats.snapshot()}

    def on_wait() -> None:
        if stop_event.is_set():
            raise _Stopped
        rep.maybe(snap)

    client = ReplayClient(conn) if conn is not None else None
    sampler = PrefetchSampler(client, depth=cfg.prefetch, on_wait=on_wait, stats=stats,
                              wait_timeout=min(1.0, cfg.report_every), on_sample=lambda: rep.maybe(snap),
                              device=None if strategy.device == "cpu" else strategy.device)

    def checkpoint(info: dict) -> None:
        if out_dir and strategy.is_publisher:
            run = {"version": version, "step": step, "elapsed": time.time() - t_start, "resumes": resumes,
                   "controller": info, "config": asdict(cfg)}
            write_checkpoint(out_dir, strategy, trainer, run, client.state() if client is not None else None)

    t_start = time.time() if t_start is None else t_start
    reports.put(Snapshot("trainer", rank, time.time(), snap()))
    info: dict = {}
    try:
        with stats.run():
            while True:
                t0 = time.time()
                sampler.plan(cfg.publish_every)
                losses = strategy.mean_over_ranks(trainer.train(sampler, steps=cfg.publish_every))
                step += cfg.publish_every
                version += 1
                if strategy.is_publisher:
                    strategy.publish(store, version, step=step)
                    info = client.published(version)
                t1 = time.time()
                reports.put(Snapshot("trainer", rank, t1, snap()))     # exact values at the cycle's edge
                done = stop_event.is_set() or (finish_event is not None and finish_event.is_set()) or \
                    (cfg.total_steps is not None and step >= cfg.total_steps) or \
                    (cfg.max_time is not None and t1 - t_start >= cfg.max_time)
                done = strategy.agree(done)
                if strategy.is_publisher:
                    if version % cfg.ckpt_every == 0 or done:
                        checkpoint(info)
                    reports.put(("cycle", rank, {"version": version, "step": step, "t0": t0, "t1": t1,
                                                 "losses": losses, "info": info, "final": done}))
                if done:
                    break
    except _Stopped:
        pass
    finally:
        rep.final(snap)
        if client is not None:
            client.stop()                 # the replay service drops this learner at once
        strategy.teardown()
