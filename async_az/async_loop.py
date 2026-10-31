"""
Asynchronous driver (step 5, restructured in step 7): every component runs continuously;
nothing waits for a phase.

    actors   : play forever with whatever version their server holds; finished games -> ingest queue
    replay   : inserts games on arrival; grants minibatches on the training budget
               (samples consumed <= replay_ratio x positions generated), in rounds across learners
    servers  : pull a newer version from the store at every round boundary
    learners : receive batch, step, publish every ``publish_every`` steps (``learner.py``)
    driver   : this process; starts and watches the others, collects their snapshots, writes the
               metrics. It holds no model and is in no process group.

A learner never asks whether it may step: its batch request simply takes longer when nothing
is owed, so an idle learner means the actors are the bottleneck (add actors or lower the
ratio; the metrics say which). On the other side ``max_owed_batches`` pauses generation when
the learners fall behind, so positions do not leave the window under-trained.

Compared with the synchronous driver three things change, all deliberate: a game in flight
across a publish has leaves answered by two versions (its version stamp records the oldest);
games enter the buffer in arrival order; and steps between publishes follow the budget, not
an iteration formula. ``metrics`` and the ``StatsLog`` of snapshots make all three visible.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import shutil
import signal
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from agents.network import default_norm
from games import make_game
from .actor import ActorConfig, run_actor_process
from .arena import ArenaConfig, run_arena_process
from .channel import channel_pair
from .controller import ControllerConfig
from .inference import run_server_process
from .learner import run_learner_process
from .params import ParameterStore
from .replay_buffer import run_replay_process
from .stats import Snapshot, StatsLog
from .tracking import SETTLE, LocalSink, Sink, TrackingConfig, perf_row, read_jsonl, truncate_jsonl
from .payload import Payload
from .transport import make_transport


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
    min_positions: int = 1000        # the learners wait for this much data before their first step
    max_owed_batches: int | None = None   # pause generation when the learners are this many batches behind
    # training
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    value_weight: float = 1.0
    arch: str = "mlp"
    hidden: int = 128
    n_layers: int = 2
    channels: int = 64
    norm: str | None = None          # "rms", "layer", "batch", "none"; None: the architecture's default
    publish_every: int = 50          # gradient steps per published version
    total_steps: int | None = None   # stop after this many steps ...
    max_time: float | None = None    # ... or this many seconds, whichever comes first
    ckpt_every: int = 10             # write the checkpoint every n versions (and at the end)
    # learners
    learners: int = 1                # learner processes (ranks)
    strategy: str | None = None      # how the ranks share the model (``parallel.py``); None: single or ddp by count
    backend: str = "gloo"            # process group backend for a distributed strategy
    learner_threads: int | None = None    # torch threads per learner (None: torch's default)
    devices: dict | None = None      # {"learners": [...], "servers": [...]} device per process; default all "cpu"
    # system
    runtime: str = "mp"              # what the roles run on: "mp" (processes, ``_Runtime``) or "ray" (``ray_runtime.py``)
    stateful_node: str | None = None # Ray: custom resource of the node that holds the run directory; learners, replay,
                                     # servers and arena are pinned there (one unit each), actors go anywhere else
    server_node: str | None = None   # Ray: custom resource the servers are pinned to instead (they then need the run
                                     # directory on shared storage to reload weights); default: with the stateful roles
    actors: int = 2
    servers: int = 1
    games: int = 16                  # G per actor
    groups: int = 2                  # K per actor
    transport: str = "queue"         # actor <-> server carrier: "queue" (one shared mp.Queue), "socket" (per-pair,
                                     # pickled) or "slots" (per-pair, raw slot layout); see transport.py
    per_row: bool = False
    prefetch: int = 2
    max_wait: float = 0.002
    server_graphs: bool = False      # CUDA servers replay their forward pass as CUDA graphs (``inference.Staging``)
    bf16: bool = False               # servers hold the net in bf16; learners train under bf16 autocast
    max_version_lag: int | None = None
    report_every: float = 1.0
    seed: int = 0
    out_dir: str | None = None
    resume: bool = False             # continue from ``out_dir/checkpoint`` (see ``Resume``)
    fresh: bool = False              # start over in a used ``out_dir`` (its params, checkpoint and metrics are removed)
    arena: ArenaConfig | None = None # the arena / pruning child (``arena.py``); needs ``out_dir``
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.norm = default_norm(self.arch, self.norm)   # saved runs compare the resolved value on resume

    def actor_config(self) -> ActorConfig:
        return ActorConfig(self.n_simulations, self.c, self.dirichlet_alpha, self.dirichlet_eps,
                           self.temperature_moves, self.games, self.groups)

    def controller_config(self) -> ControllerConfig:
        return ControllerConfig(self.replay_ratio, self.batch_size, self.max_version_lag,
                                self.min_positions, self.max_owed_batches)

    def payload(self, game) -> Payload:
        """The slot layout: a request carries one group's states, at most ceil(G / K) of them."""
        return Payload.for_game(game, -(-self.games // self.groups))

    def device_map(self) -> tuple[list[str], list[str]]:
        """``(learner devices, server devices)``, one entry per process."""
        d = self.devices or {}
        learners = list(d.get("learners") or ["cpu"] * self.learners)
        servers = list(d.get("servers") or ["cpu"] * self.servers)
        if len(learners) != self.learners or len(servers) != self.servers:
            raise ValueError(f"devices: need {self.learners} learner and {self.servers} server entries, "
                             f"got {len(learners)} and {len(servers)}")
        return learners, servers


ARCH_KEYS = ("game", "arch", "hidden", "n_layers", "channels", "norm")   # must match the saved run to resume


@dataclass
class Resume:
    """What a resumed run continues from: the checkpoint directory (``run.json``, ``model/``,
    ``buffer.pt``), its version and step, the controller counters, the elapsed time at that
    point and how many times the run was resumed before. Each process reads its own part:
    the learners the model, the replay process the buffer and counters, the driver the
    metrics; the store is truncated to just below ``version`` so the learner republishes it."""
    dir: Path
    version: int
    step: int
    controller: dict
    elapsed: float
    resumes: int


def find_checkpoint(out_dir: Path) -> Path | None:
    """``out_dir/checkpoint``, or ``checkpoint.old`` if a crash hit between the two renames of
    ``write_checkpoint``; ``None`` when there is none."""
    for name in ("checkpoint", "checkpoint.old"):
        if (out_dir / name / "run.json").exists():
            return out_dir / name
    return None


def load_resume(out_dir: Path, cfg: AsyncConfig) -> Resume:
    ck = find_checkpoint(out_dir)
    if ck is None:
        raise FileNotFoundError(f"{out_dir}: no checkpoint to resume from")
    run = json.loads((ck / "run.json").read_text())
    saved = run.get("config", {})
    bad = [k for k in ARCH_KEYS if saved.get(k) != getattr(cfg, k)]
    if bad:
        raise ValueError(f"cannot resume {out_dir}: {bad} differ from the saved run "
                         f"({ {k: saved.get(k) for k in bad} })")
    version = int(run["version"])
    elapsed = float(run["elapsed"]) if "elapsed" in run else \
        max((m["elapsed"] for m in load_metrics(out_dir, version)), default=0.0)
    return Resume(ck, version, int(run["step"]), dict(run.get("controller", {})), elapsed, int(run.get("resumes", 0)))


def load_metrics(out_dir: Path, up_to_version: int | None = None) -> list[dict]:
    """The rows of ``metrics.jsonl`` (one per published version), up to ``up_to_version`` if given
    (rows after the checkpoint belong to the versions the store forgets on resume). A run from
    before the JSON-lines file has its ``metrics.json`` read instead."""
    if (out_dir / "metrics.jsonl").exists():
        rows = read_jsonl(out_dir / "metrics.jsonl")
    elif (out_dir / "metrics.json").exists():
        rows = json.loads((out_dir / "metrics.json").read_text())
    else:
        return []
    return [m for m in rows if up_to_version is None or m["version"] <= up_to_version]


def has_run(out_dir: Path) -> bool:
    return (out_dir / "params" / "latest").exists() or find_checkpoint(out_dir) is not None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _child_main(target, args, kwargs):
    """Process target wrapper: the terminal sends Ctrl-C to the whole process group, but only
    the driver should act on it (it asks the run to finish); the children ignore SIGINT."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    return target(*args, **kwargs)


def _process(ctx, target, args=(), kwargs=None, name=None) -> mp.Process:
    return ctx.Process(target=_child_main, args=(target, tuple(args), dict(kwargs or {})), name=name)


def _spawn(ctx, device: str, **kw) -> mp.Process:
    """Start a child pinned to ``device``. A ``cuda:N`` entry masks the child to that one GPU
    (it sees it as ``cuda``), so no process can touch a GPU it was not given."""
    key, saved = "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")
    if device.startswith("cuda:"):
        os.environ[key] = device.split(":", 1)[1]
        device = "cuda"
    try:
        kwargs = {**kw.pop("kwargs", {}), "device": device}
        p = _process(ctx, **kw, kwargs=kwargs)
        p.start()
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
    return p


class _Runtime:
    """The child processes of one async run; everything handed to a child stays referenced here
    (spawn children open queues and semaphores by name only after importing).

    Start order: learners first (the publisher writes version 0 to the store and reports
    ``ready``), then the replay process, the servers (which load version 0) and the actors."""

    def __init__(self, cfg: AsyncConfig, game, store: ParameterStore, ctx, t_start: float,
                 resume: Resume | None = None):
        self.cfg, self.store = cfg, store
        self.transport = t = make_transport(cfg.transport, ctx, cfg.servers, payload=cfg.payload(game))
        self.eps = eps = [t.actor_endpoint(i, capacity=cfg.groups) for i in range(cfg.actors)]
        self.ingest = ctx.Queue(maxsize=4 * cfg.actors * cfg.games)   # fills only when generation is braked
        self.reports = ctx.Queue()           # every child's snapshots, and the learners' messages, in order
        self.events: queue.Queue = queue.Queue()   # the messages, routed by the collector
        self.stop = ctx.Event()              # servers
        self.stop_actors = ctx.Event()       # actors stop first (see close())
        self.stop_learners = ctx.Event()
        self.finish = ctx.Event()            # graceful: the learners end at the next cycle boundary (with a checkpoint)
        self.stop_replay = ctx.Event()
        self.log = StatsLog()
        self.roles: list[dict] = []          # every process's identity, from its ("hello", ...) message
        self._closing = False
        self._collector = threading.Thread(target=self._collect, daemon=True)
        self._collector.start()
        learner_devs, server_devs = cfg.device_map()
        init = f"tcp://127.0.0.1:{_free_port()}" if cfg.learners > 1 else None   # the process group's rendezvous
        conns, self.learners = [], []
        for r in range(cfg.learners):
            learner_end, service_end = channel_pair(ctx)
            conns.append(service_end)
            self.learners.append(_spawn(ctx, learner_devs[r], target=run_learner_process,
                                        args=(r, cfg.learners, cfg, store, learner_end, self.reports, self.stop_learners),
                                        kwargs=dict(init=init, t_start=t_start, finish_event=self.finish,
                                                    resume=resume),
                                        name=f"learner{r}"))
            learner_end.release()            # the child holds the only copy: if it dies, the replay process sees EOF
        self.replay = _process(ctx, target=run_replay_process,
                                  args=(game.name, cfg.window_games, cfg.augment, cfg.seed, self.ingest, conns, False),
                                  kwargs=dict(controller=cfg.controller_config(), report_queue=self.reports,
                                              report_every=cfg.report_every, stop_event=self.stop_replay,
                                              resume=None if resume is None else
                                              {"buffer": str(resume.dir / "buffer.pt"), "controller": resume.controller,
                                               "version": resume.version}), name="replay")
        self.servers = []
        self.actors = []
        self.procs = [*self.learners, self.replay]
        self.ready = self._wait_ready()
        self.servers = [_spawn(ctx, server_devs[j], target=run_server_process, args=(t.server_endpoint(j), None, self.stop),
                               kwargs=dict(max_wait=cfg.max_wait, per_row=cfg.per_row, store=store,
                                           slot=store.register_server(), max_version_lag=cfg.max_version_lag,
                                           report_queue=self.reports, report_every=cfg.report_every,
                                           server_id=j, graphs=cfg.server_graphs, bf16=cfg.bf16), name=f"server{j}")
                        for j in range(cfg.servers)]
        # actor seeds: a resumed segment must not replay the first games' noise and sampling draws
        seed_base = cfg.seed * 1000 + (0 if resume is None else 1_000_003 * (resume.resumes + 1))
        self.arena = None
        if cfg.arena is not None:
            self.arena = _process(ctx, target=run_arena_process, args=(cfg.out_dir, game.name, cfg.arena, self.stop),
                                  kwargs=dict(report_queue=self.reports), name="arena")
            self.arena.start()
        self.actors = [_process(ctx, target=run_actor_process,
                                   args=(game.name, ep, cfg.actor_config(), seed_base + i, None, self.ingest),
                                   kwargs=dict(stop_event=self.stop_actors, report_queue=self.reports,
                                               report_every=cfg.report_every), name=f"actor{i}")
                       for i, ep in enumerate(eps)]
        self.replay.start()
        for p in self.actors:
            p.start()
        self.procs = [*self.learners, self.replay, *self.servers, *self.actors] + ([self.arena] if self.arena else [])

    def _collect(self) -> None:
        while not self._closing:
            self._route(timeout=0.2)
        while self._route(timeout=0.0):
            pass

    def _route(self, timeout: float) -> bool:
        try:
            item = self.reports.get(block=timeout > 0, timeout=timeout or None)
        except queue.Empty:
            return False
        if isinstance(item, Snapshot):
            self.log.add(item)
        elif item[0] == "hello":
            self.roles.append(item[2])
        else:
            self.events.put(item)
        return True

    def _wait_ready(self) -> dict:
        while True:
            try:
                kind, _rank, data = self.events.get(timeout=1.0)
            except queue.Empty:
                self.check_alive()
                continue
            if kind == "ready":
                return data

    def check_alive(self) -> None:
        """Raise if a child died. A learner that exited cleanly is expected at the end of the run."""
        dead = [p.name for p in self.procs if p.exitcode is not None and not (p in self.learners and p.exitcode == 0)]
        if dead:
            raise RuntimeError(f"process(es) exited: {dead}")

    def learners_done(self) -> bool:
        return all(p.exitcode is not None for p in self.learners)

    def close(self) -> None:
        # Order matters: a child with unflushed queue puts blocks at exit until a reader takes
        # them. Actors first, while the servers still drain the request queue, the replay
        # process the ingest queue and the collector the reports; then the learners (one still
        # waiting for a batch leaves at once); then the replay service and the servers.
        self.stop_actors.set()
        for p in self.actors:
            p.join(30)
        self.stop_learners.set()
        for p in self.learners:
            p.join(30)
        self.stop_replay.set()
        self.stop.set()                      # servers and the arena (which terminates a match in progress)
        for p in [self.replay, *self.servers] + ([self.arena] if self.arena else []):
            p.join(30)
        for p in self.procs:
            if p.is_alive():
                p.kill()
        time.sleep(0.2)              # let the last snapshots land
        self._closing = True
        self._collector.join(5)
        self.transport.close()


@contextmanager
def _signals_finish(rt: _Runtime, verbose: bool, repeat_after: float = 1.0):
    """While a run is live (through its close), SIGTERM / SIGINT ask it to finish: the learners
    complete the cycle, publish, write the checkpoint and report the final cycle, and the
    driver closes as after ``max_time``. The same signal again, more than ``repeat_after``
    seconds later, is the hard stop (the learners leave at once, no checkpoint); sooner it is
    taken as a duplicate (``uv run`` forwards a signal to its child, and a ``pkill -f`` that
    matches both delivers two). Handlers can only live in the main thread; elsewhere (tests
    driving runs from a thread) nothing is installed and the signals keep their default effect."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    first: list[float] = []

    def on_signal(signum, _frame):
        now = time.monotonic()
        if not first:
            first.append(now)
            rt.finish.set()
            if verbose:
                print(f"{signal.Signals(signum).name}: finishing the cycle and writing the checkpoint "
                      "(the same signal again after a second stops at once)", flush=True)
        elif now - first[0] > repeat_after and not rt.stop_learners.is_set():
            rt.stop_learners.set()
            if verbose:
                print(f"{signal.Signals(signum).name} again: stopping now", flush=True)

    saved = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for s, h in saved.items():
            signal.signal(s, h)


def train_async(cfg: AsyncConfig, verbose: bool = True, tracking: TrackingConfig | None = None,
                sinks: Sequence[Sink] = ()):
    """Returns ``(net, metrics, log)``: the final published weights, one metrics row per published
    version (losses, controller and lag gauges, and the probe over that cycle, see ``probe.py``),
    and the snapshot log. SIGTERM / SIGINT end the run gracefully (``_signals_finish``).

    ``tracking`` sets the reporting knobs and ``sinks`` the extra consumers of the driver's
    streams (``tracking.py``); with ``out_dir`` a ``LocalSink`` is always among them."""
    tracking = tracking or TrackingConfig()
    if cfg.total_steps is None and cfg.max_time is None:
        raise ValueError("set total_steps and/or max_time")
    if cfg.learners > 1 and cfg.strategy == "single":
        raise ValueError("strategy 'single' is one learner; use 'ddp' (or leave strategy unset) for more")
    if cfg.arena is not None and not cfg.out_dir:
        raise ValueError("the arena needs out_dir (it reads params/ and writes arena.jsonl there)")
    if cfg.runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {cfg.runtime!r}; one of {RUNTIMES}")
    game = make_game(cfg.game)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else None
    resume: Resume | None = None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.resume:
            resume = load_resume(out_dir, cfg)
            if (out_dir / "snapshots.jsonl").exists():      # the previous segment's log, set aside
                os.replace(out_dir / "snapshots.jsonl", out_dir / f"snapshots_to_v{resume.version}.jsonl")
            if not (out_dir / "metrics.jsonl").exists() and (out_dir / "metrics.json").exists():   # an older run
                (out_dir / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in load_metrics(out_dir)))
            truncate_jsonl(out_dir / "metrics.jsonl", lambda r: r["version"] <= resume.version)
            truncate_jsonl(out_dir / "perf.jsonl", lambda r: r["elapsed"] <= resume.elapsed)
            # measurements of versions after the checkpoint describe weights the resumed run replaces
            truncate_jsonl(out_dir / "arena.jsonl", lambda r: r["version"] <= resume.version)
        elif has_run(out_dir):
            if not cfg.fresh:
                raise FileExistsError(f"{out_dir} already holds a run; set resume=True (--resume) to continue it "
                                      "or fresh=True (--fresh) to start over")
            for name in ("params", "checkpoint", "checkpoint.old", "checkpoint.tmp", "arena"):
                shutil.rmtree(out_dir / name, ignore_errors=True)
            for name in ("metrics.json", "metrics.jsonl", "snapshots.jsonl", "arena.jsonl", "perf.jsonl", "roles.jsonl",
                         "wandb_id.txt"):
                (out_dir / name).unlink(missing_ok=True)
        (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    # wall-clock stamps (t_start, t0, t1) align with the children's snapshots; on resume the elapsed
    # time (and max_time) continue from the checkpoint
    t_start = time.time() - (resume.elapsed if resume is not None else 0.0)
    sinks = ([LocalSink(out_dir, 0 if resume is None else resume.resumes + 1)] if out_dir else []) + list(sinks)
    if tracking.wandb_project:               # before the runtime: a failed init leaves no children behind
        from .wandb_sink import WandbSink
        expected = cfg.learners + cfg.servers + cfg.actors + 1 + (1 if cfg.arena is not None else 0)
        sinks.append(WandbSink(asdict(cfg), tracking, out_dir, resume, expected_roles=expected))
    try:
        rt = make_runtime(cfg, game, out_dir / "params" if out_dir else Path(_tmpdir()) / "params", t_start, resume)
    except BaseException:
        for s in sinks:
            s.close()
        raise
    metrics: list[dict] = load_metrics(out_dir, resume.version) if resume is not None else []
    version, step = (resume.version, resume.step) if resume is not None else (0, 0)
    n_roles, next_perf = 0, time.time() + tracking.perf_every
    if verbose:
        print(f"{cfg.game}: {rt.ready['describe']}, {rt.ready['n_params']} params, async: {cfg.actors} actors x "
              f"G{cfg.games} K{cfg.groups}, {cfg.servers} server(s), {cfg.learners} learner(s), ratio {cfg.replay_ratio}, "
              f"window {cfg.window_games} games, publish every {cfg.publish_every} steps"
              + (f", resumed from v{resume.version} (step {resume.step}, {resume.elapsed:.0f}s)" if resume else ""))
    for s in sinks:
        s.start(rt.ready)
    with _signals_finish(rt, verbose):
        try:
            while True:
                for role in rt.roles[n_roles:]:
                    for s in sinks:
                        s.hello(role)
                n_roles = len(rt.roles)
                now = time.time()
                if now >= next_perf:
                    next_perf += tracking.perf_every
                    if next_perf <= now:             # fell behind (a long stall): skip the missed rows
                        next_perf = now + tracking.perf_every
                    row = perf_row(rt.log, now - SETTLE, tracking.perf_window, t_start, version, step)
                    if row is not None:
                        for s in sinks:
                            s.perf(row)
                        if verbose:
                            print(_perf_line(row), flush=True)
                try:
                    kind, _rank, c = rt.events.get(timeout=1.0)
                except queue.Empty:
                    rt.check_alive()
                    if rt.learners_done() and rt.events.empty():
                        raise RuntimeError("the learners exited without a final cycle")
                    continue
                if kind == "arena":
                    for s in sinks:
                        s.arena(c)
                    continue
                if kind != "cycle":
                    continue
                t0, t1, info, version, step = c["t0"], c["t1"], c["info"], c["version"], c["step"]
                m = {"version": c["version"], "step": c["step"], "elapsed": t1 - t_start, "t0": t0, "t1": t1,
                     **{k: c["losses"][k] for k in ("loss_policy", "loss_value", "loss")},
                     **{k: v for k, v in info.items() if isinstance(v, (int, float))}}
                metrics.append(m)
                if verbose:
                    print(f"v{m['version']:4d} step {m['step']:6d} {m['elapsed']:6.0f}s  loss p {m['loss_policy']:.3f} v {m['loss_value']:.3f}  "
                          f"buf {m.get('positions', 0):6d}  owed {m.get('samples_owed', 0):8.0f}  "
                          f"age {m.get('sampled_age_mean', 0):4.1f}  ratio {m['samples_consumed'] / max(m['positions_generated'], 1):5.2f}  "
                          f"games {m.get('games_added', 0):7d}  length {m.get('selfplay_length', 0):5.1f}  "
                          f"first W/D/L {m.get('selfplay_first_win', 0):.2f}/{m.get('selfplay_draw', 0):.2f}/"
                          f"{m.get('selfplay_first_loss', 0):.2f}", flush=True)
                for s in sinks:
                    s.cycle(m)
                if c["final"]:
                    break
            net, _ = rt.store.load()         # before close(): the Ray runtime takes its board down with it
        finally:
            rt.close()
            if out_dir:
                rt.log.dump(out_dir / "snapshots.jsonl")
            for s in sinks:
                s.close()
    return net, metrics, rt.log


def _perf_line(r: dict) -> str:
    return (f"perf {r['elapsed']:6.0f}s  {r.get('states_per_s', 0):7.0f} states/s  {r.get('positions_per_s', 0):6.1f} pos/s  "
            f"{r.get('games_per_s', 0):5.2f} games/s  {r.get('steps_per_s', 0):5.2f} steps/s  "
            f"idle actor {r.get('actor_idle', 0):.0%} server {r.get('server_idle', 0):.0%} "
            f"trainer {r.get('trainer_idle', 0):.0%}  server lag {r.get('server_lag_mean', 0):.2f}  "
            f"bottleneck {r.get('bottleneck')}")


RUNTIMES = ("mp", "ray")             # processes on this machine; Ray actors (``ray_runtime.py``)


def make_runtime(cfg: AsyncConfig, game, params_dir: Path, t_start: float, resume: Resume | None):
    """The runtime ``train_async`` drives, chosen by ``cfg.runtime`` (Ray plan step 2, seam C), with
    its parameter store built and, on resume, truncated to the checkpoint's version (the learner
    republishes the checkpoint as that version).

    What the driver loop and ``_signals_finish`` use of a runtime, i.e. what a sibling runtime
    mirrors: ``store``; ``ready`` (the publisher's ready record); ``events`` (a local queue of the
    children's messages); ``log`` (the snapshot log); ``roles`` (the children's identities, from their
    ``hello``); the ``finish`` and ``stop_learners`` flags
    the signal handler sets; ``check_alive()``, ``learners_done()`` and ``close()``."""
    if cfg.runtime == "mp":
        ctx = mp.get_context("spawn")
        store = ParameterStore(params_dir, ctx)
        if resume is not None:
            store.truncate(resume.version)
        return _Runtime(cfg, game, store, ctx, t_start, resume)
    if cfg.runtime == "ray":
        from .ray_runtime import make_ray_runtime          # the multiprocessing path never imports Ray
        return make_ray_runtime(cfg, game, params_dir, t_start, resume)
    raise ValueError(f"unknown runtime {cfg.runtime!r}; one of {RUNTIMES}")


def _tmpdir() -> str:
    import tempfile
    return tempfile.mkdtemp(prefix="async_az_")
