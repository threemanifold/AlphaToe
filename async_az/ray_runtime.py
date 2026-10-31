"""
The Ray runtime (Ray plan step 4): ``_Runtime`` of ``async_loop.py`` with every process a Ray
actor and every primitive its Ray flavour (``ray_primitives.py``). The roles' entry functions
run verbatim inside ``Role`` actors; the driver loop in ``train_async`` does not know which
runtime it drives (``make_runtime``, seam C).

Same start order as ``_Runtime``: learners (the publisher writes version 0 and reports
``ready``), the replay service, the servers, the arena, the actors. Liveness is the ``run``
reference of each role (pending while it runs; a learner that returned is expected at the end
of the run); ``close`` sets the flags in the same order, waits on the references with the same
bounds, and kills what is left.

The request path (actors <-> servers) follows ``cfg.transport`` as in the mp runtime: ``socket``
and ``slots`` are the existing per-pair connections at ``host:port`` addresses picked on the
servers' nodes (``Role.address``; the endpoints are plain data until first use, the actors
connect when the servers listen), so Ray is off the hot path; ``queue`` is the Ray-queue
transport (one queue actor, a remote call per operation: the link measured in steps 7-8).

Placement: every role asks for one CPU; a ``cuda:N`` device entry becomes a share of one GPU
(the roles listed on the same device split it, so a learner and a server colocate on one GPU
as on RunPod) and the role sees its device as ``cuda``, Ray setting the mask. Several learners
rendezvous on the rank-0 learner's node (``Role.rendezvous``), so they may sit on any nodes.
Across nodes, ``cfg.stateful_node`` names a custom resource declared on the node that holds the
run directory (``ray start --resources='{"stateful": 100}'``): learners, replay, servers and
arena ask for one unit each and land there; the actors, which touch no files, ask for none and
fill whatever CPU slots the other nodes offer. ``cfg.server_node`` pins the servers to another
resource instead; they then reload weights through the run directory on shared storage.

Ray itself: ``make_ray_runtime`` connects if nobody has (``ray.init()``: local, or the cluster
named by ``RAY_ADDRESS``) and then shuts Ray down in ``close``; a session started before
``train_async`` (the tests, a cluster driver) is left alone.
"""
from __future__ import annotations

import os

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")   # Ray's uv-run worker hook hangs here

import queue
import threading
import time
from pathlib import Path

import ray

from .actor import run_actor_process
from .arena import run_arena_process
from .inference import run_server_process
from .learner import run_learner_process
from .params import ParameterStore
from .ray_primitives import RayBoard, RayFlags, RayQueue, RayQueueTransport, ray_channel_pair
from .replay_buffer import run_replay_process
from .stats import Snapshot, StatsLog
from .transport import make_transport


@ray.remote
class Role:
    """A worker process running one role's entry function; ``run`` returns when the role does.
    ``address()`` is a free ``ip:port`` on this actor's node, picked where it is used (a server's
    listening address, asked before its ``run``); ``rendezvous()`` is the same as a ``tcp://`` URL
    for the learners' process group (asked of the rank-0 learner)."""

    def run(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def address(self) -> str:
        import socket
        with socket.socket() as s:
            s.bind(("", 0))
            port = s.getsockname()[1]
        return f"{ray.util.get_node_ip_address()}:{port}"

    def rendezvous(self) -> str:
        return "tcp://" + self.address()


class _Live:
    """One started role: its actor handle, its run reference, and the process-like view
    (``exitcode``, ``join``, ``kill``) the runtime uses."""

    def __init__(self, name: str, fn=None, args=(), kwargs=None, num_cpus: float = 1, num_gpus: float = 0,
                 resources: dict | None = None):
        self.name = name
        self.handle = Role.options(num_cpus=num_cpus, num_gpus=num_gpus, resources=resources or {}).remote()
        self.ref = None
        if fn is not None:
            self.start(fn, args, kwargs)

    def start(self, fn, args=(), kwargs=None) -> None:
        self.ref = self.handle.run.remote(fn, *args, **(kwargs or {}))

    @property
    def exitcode(self) -> int | None:
        done, _ = ray.wait([self.ref], timeout=0)
        if not done:
            return None
        try:
            ray.get(self.ref)
            return 0
        except Exception:                 # the role raised (RayTaskError) or was killed (RayActorError)
            return 1

    def error(self) -> str:
        try:
            ray.get(self.ref)
            return ""
        except Exception as e:
            return str(e).strip().splitlines()[-1]

    def join(self, timeout: float) -> None:
        ray.wait([self.ref], timeout=timeout)

    def kill(self) -> None:
        ray.kill(self.handle, no_restart=True)


def _gpu_shares(devices: list[str]) -> dict[str, float]:
    """The GPU fraction each ``cuda:N`` entry gets: one GPU split among the roles listed on it."""
    counts: dict[str, int] = {}
    for d in devices:
        if d.startswith("cuda"):
            counts[d] = counts.get(d, 0) + 1
    return {d: 1.0 / n for d, n in counts.items()}


class RayRuntime:
    def __init__(self, cfg, game, store: ParameterStore, t_start: float, resume=None, owns_ray: bool = False):
        self.cfg, self.store, self._owns_ray = cfg, store, owns_ray
        learner_devs, server_devs = cfg.device_map()
        shares = _gpu_shares(learner_devs + server_devs)

        def placement(device: str) -> dict:
            return dict(num_gpus=shares.get(device, 0.0), kwargs_device="cuda" if device.startswith("cuda") else device)

        pin = {cfg.stateful_node: 1} if cfg.stateful_node else None    # the roles that touch the run directory
        server_pin = {cfg.server_node: 1} if cfg.server_node else pin   # servers elsewhere: weights via shared storage
        # the servers' actors exist first: a per-pair transport listens at addresses on their nodes
        self.servers = [_Live(f"server{j}", num_gpus=placement(server_devs[j])["num_gpus"], resources=server_pin)
                        for j in range(cfg.servers)]
        self.transport = t = self._make_transport(game)
        self.eps = eps = [t.actor_endpoint(i, capacity=cfg.groups) for i in range(cfg.actors)]
        self.ingest = RayQueue(maxsize=4 * cfg.actors * cfg.games)
        self.reports = RayQueue()
        self.events: queue.Queue = queue.Queue()
        flags = RayFlags()
        self.stop, self.stop_actors, self.stop_learners, self.finish, self.stop_replay = (
            flags.event(n) for n in ("stop", "stop_actors", "stop_learners", "finish", "stop_replay"))
        self.log = StatsLog()
        self.roles: list[dict] = []          # every process's identity, from its ("hello", ...) message
        self._closing = False
        self._collector = threading.Thread(target=self._collect, daemon=True)
        self._collector.start()
        self.learners = [_Live(f"learner{r}", num_gpus=placement(learner_devs[r])["num_gpus"], resources=pin)
                         for r in range(cfg.learners)]
        init = ray.get(self.learners[0].handle.rendezvous.remote()) if cfg.learners > 1 else None
        conns = []
        for r, live in enumerate(self.learners):
            learner_end, service_end = ray_channel_pair()
            conns.append(service_end)
            live.start(run_learner_process,
                       args=(r, cfg.learners, cfg, store, learner_end, self.reports, self.stop_learners),
                       kwargs=dict(device=placement(learner_devs[r])["kwargs_device"], init=init, t_start=t_start,
                                   finish_event=self.finish, resume=resume))
            learner_end.release()
        self.actors, self.arena = [], None
        self.replay = None
        self.procs = list(self.learners)
        self.ready = self._wait_ready()
        self.replay = _Live("replay", run_replay_process, resources=pin,
                            args=(game.name, cfg.window_games, cfg.augment, cfg.seed, self.ingest, conns, False),
                            kwargs=dict(controller=cfg.controller_config(), report_queue=self.reports,
                                        report_every=cfg.report_every, stop_event=self.stop_replay,
                                        resume=None if resume is None else
                                        {"buffer": str(resume.dir / "buffer.pt"), "controller": resume.controller,
                                         "version": resume.version}))
        for j, live in enumerate(self.servers):
            live.start(run_server_process, args=(t.server_endpoint(j), None, self.stop),
                       kwargs=dict(device=placement(server_devs[j])["kwargs_device"], max_wait=cfg.max_wait,
                                   per_row=cfg.per_row, store=store, slot=store.register_server(),
                                   max_version_lag=cfg.max_version_lag, report_queue=self.reports,
                                   report_every=cfg.report_every, server_id=j))
        seed_base = cfg.seed * 1000 + (0 if resume is None else 1_000_003 * (resume.resumes + 1))
        if cfg.arena is not None:
            self.arena = _Live("arena", run_arena_process, args=(cfg.out_dir, game.name, cfg.arena, self.stop),
                               kwargs=dict(report_queue=self.reports), num_cpus=cfg.arena.workers, resources=pin)   # its match script runs that many workers
        self.actors = [_Live(f"actor{i}", run_actor_process,
                             args=(game.name, ep, cfg.actor_config(), seed_base + i, None, self.ingest),
                             kwargs=dict(stop_event=self.stop_actors, report_queue=self.reports,
                                         report_every=cfg.report_every))
                       for i, ep in enumerate(eps)]
        self.procs = [*self.learners, self.replay, *self.servers, *self.actors] + ([self.arena] if self.arena else [])

    def _make_transport(self, game):
        """``cfg.transport`` as in the mp runtime: the per-pair transports at ``host:port`` addresses
        picked on the servers' nodes; ``queue`` is the Ray-queue transport."""
        cfg = self.cfg
        if cfg.transport == "queue":
            return RayQueueTransport()
        addresses = ray.get([live.handle.address.remote() for live in self.servers])
        return make_transport(cfg.transport, None, cfg.servers, payload=cfg.payload(game), addresses=addresses)

    # ------------------------------------------------------------------ the driver's view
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
        except Exception:                 # the reports queue was shut down under us (close)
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
        """Raise if a role died. A learner that returned cleanly is expected at the end of the run."""
        dead = [p for p in self.procs if p.exitcode is not None and not (p in self.learners and p.exitcode == 0)]
        if dead:
            raise RuntimeError("role(s) exited: " + "; ".join(f"{p.name}: {p.error() or 'returned'}" for p in dead))

    def learners_done(self) -> bool:
        return all(p.exitcode is not None for p in self.learners)

    def close(self) -> None:
        # Same order as _Runtime.close: actors first, then the learners, then the replay service,
        # the servers and the arena; whatever is still running after the bounded waits is killed.
        self.stop_actors.set()
        for p in self.actors:
            p.join(30)
        self.stop_learners.set()
        for p in self.learners:
            p.join(30)
        self.stop_replay.set()
        self.stop.set()
        for p in [self.replay, *self.servers] + ([self.arena] if self.arena else []):
            p.join(30)
        for p in self.procs:
            if p.exitcode is None:
                p.kill()
        time.sleep(0.2)                   # let the last snapshots land
        self._closing = True
        self._collector.join(5)
        self.transport.close()
        self.ingest.shutdown()
        self.reports.shutdown()
        if self._owns_ray:
            ray.shutdown()


OBJECT_STORE_BYTES = 256 * 1024 ** 2    # our payloads are kilobytes; small enough to stay in a container's /dev/shm


def _local_resources() -> dict:
    """What a local ``ray.init`` is told about the machine. In a container the CPU quota is what the
    launcher was sized by (``AZ_WORKERS``), not the host's core count Ray may detect; the object
    store is kept small (Ray's default, 30 % of RAM, exceeds a container's ``/dev/shm`` and falls
    back to ``/tmp``)."""
    res = dict(object_store_memory=OBJECT_STORE_BYTES)
    if os.environ.get("AZ_WORKERS"):
        res["num_cpus"] = int(os.environ["AZ_WORKERS"])
    return res


def make_ray_runtime(cfg, game, params_dir: Path, t_start: float, resume) -> RayRuntime:
    """``make_runtime``'s Ray branch: connect to Ray if nobody has, the store on a Ray board,
    truncated on resume, and the runtime."""
    from ray._private import ray_constants
    if ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV:       # read once, when ray is imported
        raise RuntimeError("Ray was imported with its uv-run worker hook on: set RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 "
                           "before the first `import ray` (the workers would otherwise fail to start)")
    owns = not ray.is_initialized()
    if owns:
        if os.environ.get("RAY_ADDRESS"):       # a running cluster (its nodes declared their resources at `ray start`)
            ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
        else:
            ray.init(include_dashboard=False, logging_level="ERROR", **_local_resources())
    resources = ray.cluster_resources()
    needed = cfg.learners + 1 + cfg.servers + cfg.actors + (cfg.arena.workers if cfg.arena is not None else 0)
    have = resources.get("CPU", 0)
    if have < needed:          # every role holds one CPU slot for its lifetime: short of slots, Ray waits forever
        raise RuntimeError(f"the roles need {needed} CPU slots (learners + replay + servers + actors + arena workers), "
                           f"Ray offers {have:g}: fewer actors, or a bigger box / AZ_WORKERS")
    for name, need in ((cfg.stateful_node, cfg.learners + 1 + (1 if cfg.arena is not None else 0) +
                        (0 if cfg.server_node else cfg.servers)),
                       (cfg.server_node, cfg.servers)):
        if name and resources.get(name, 0) < need:      # pinned to a resource no node offers: Ray would wait forever
            raise RuntimeError(f"node resource {name!r}: the pinned roles need {need} units, the cluster offers "
                               f"{resources.get(name, 0):g} (declare it at `ray start --resources`)")
    store = ParameterStore(params_dir, board=RayBoard())
    if resume is not None:
        store.truncate(resume.version)
    return RayRuntime(cfg, game, store, t_start, resume, owns_ray=owns)
