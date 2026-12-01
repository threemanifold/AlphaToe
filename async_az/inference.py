"""
Inference server (step 3): loops over ``serve_once`` with a policy-value network.

Takes whatever requests are waiting (up to ``max_requests``, waiting at most ``max_wait`` s
for the first), evaluates them as one batch, replies with the weight ``version``. Never
waits on an actor. ``device`` is a parameter; CPU for now.

Weights: ``load(path)`` takes the version from inside the file (a ``ParameterStore`` wrote
it); with a ``store``, ``maybe_reload()`` runs between rounds and pulls a newer version at
that batch boundary, then reports what it serves in its store ``slot``.

Generation bound (step 5): with ``max_version_lag`` the server refuses to answer while it is
more than that many versions behind the store's newest, retrying the load until it has caught
up; its actors then block on their inboxes. Because every round boundary pulls, the bound is
only ever hit when a load fails or is slow; the brake that matters when the *trainer* is the
slow side is the replay process's owed cap (see ``controller.py``).
"""
from __future__ import annotations

import time

import numpy as np

from .params import ParameterStore, version_of
from .stats import Reporter, Stats, hello
from .transport import Request, ServerEndpoint, serve_once

# How a server's time is partitioned (see ``Stats``):
#   eval      forward pass
#   io        rest of a non-empty round: receive + batch assembly + reply (the per-message work)
#   idle      blocked in take before the first request arrived, whether one did (the rest of
#             that round is io) or not (an ``empty`` take). Starvation, independent of max_wait:
#             the actors are not posting fast enough to keep the server busy.
#   reload    loading a newer version from the store
#   version_lag_wait  refusing to serve while behind by more than max_version_lag (its reloads excluded)
SERVER_SECTIONS = ("eval", "io", "idle", "reload", "version_lag_wait")
# not_visible: a published file not here yet; lag_states: states served x versions the store's newest
# was ahead when the round's replies went out (over ``states``: the mean lag of the answering network)
SERVER_COUNTERS = ("rounds", "states", "reloads", "empty", "not_visible", "lag_states")
# Seconds spent 0, 1, 2 and 3 or more versions behind (states: they overlap the sections)
LAG_STATES = ("lag0", "lag1", "lag2", "lag3")


class Staging:
    """The GPU server's host buffers (transport step 5): the round's batch is gathered into
    pinned uint8/bool input buffers, copied to the device in one non-blocking transfer each
    and cast to float32 there, and the outputs come back into pinned float32 buffers with one
    stream synchronisation; responses are packed from views of those (valid until the next
    round). Removes the host-side float32 conversion (4x the bytes on the bus) and one of the
    two synchronisations of ``predict_batch``; the buffers and the single sync point are what a
    pipelined server (upload round i+1 while round i computes) will build on. Grows on demand.
    ``pin=False`` is the same path on pageable memory (tests, CPU).

    ``dtype``: the net's dtype (bf16 servers); the uint8 inputs are cast to it on the device.

    ``graphs`` (CUDA): the forward pass is captured as a CUDA graph per batch-size bucket (a
    multiple of ``GRAPH_BUCKET``), on static device inputs, and replayed: one launch instead of
    one per kernel, which is most of a round for a small net. A round of ``n`` states runs the
    bucket above ``n``; the padding rows hold an earlier round's states and their outputs are
    dropped. A graph reads the parameters at their capture addresses, so the weights must be
    updated in place (``InferenceServer.load``). The graphs share one memory pool; that is safe
    because rounds are serial and a round's outputs are copied out before the next replay."""

    GRAPH_BUCKET = 64

    def __init__(self, device: str, pin: bool = True, graphs: bool = False, dtype=None):
        import torch
        self._torch, self.device, self.pin = torch, torch.device(device), pin
        self.graphs = graphs and self.device.type == "cuda"
        self.dtype = dtype or torch.float32
        self.capacity = 0
        self._obs = self._mask = self._priors = self._values = None
        self._x = self._m = None         # static device inputs of the graphs
        self._graphs: dict = {}          # bucket -> (graph, probs, values)
        self._pool = None

    def _ensure(self, n: int, obs_shape: tuple, obs_dtype, action_size: int) -> None:
        if n <= self.capacity and self._obs is not None and self._obs.shape[1:] == obs_shape and self._obs.dtype == obs_dtype:
            return
        torch, cap = self._torch, max(n, 2 * self.capacity, 256)
        mk = lambda shape, dtype: torch.empty(shape, dtype=dtype, pin_memory=self.pin)
        self._obs, self._mask = mk((cap, *obs_shape), obs_dtype), mk((cap, action_size), torch.bool)
        self._priors, self._values = mk((cap, action_size), torch.float32), mk((cap,), torch.float32)
        self.capacity = cap
        if self.graphs:                  # new static inputs: the old graphs read the old ones
            cap = -(-cap // self.GRAPH_BUCKET) * self.GRAPH_BUCKET
            self._x = torch.zeros((cap, *obs_shape), dtype=obs_dtype, device=self.device)
            self._m = torch.ones((cap, action_size), dtype=torch.bool, device=self.device)
            self._graphs.clear()

    def gather(self, reqs: list[Request]) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate the requests' states into the pinned input buffers; returns views."""
        n = sum(r.n for r in reqs)
        first = reqs[0]
        self._ensure(n, tuple(first.obs.shape[1:]), self._torch.from_numpy(first.obs[:0]).dtype, first.mask.shape[1])
        obs, mask = self._obs.numpy()[:n], self._mask.numpy()[:n]
        np.concatenate([r.obs for r in reqs], out=obs)
        np.concatenate([r.mask for r in reqs], out=mask)
        return obs, mask

    def _forward(self, net, x, m):
        return net.forward_masked(x.to(self.dtype), m)

    def _capture(self, net, b: int):
        """Capture the forward pass of a ``b``-row batch on the static inputs."""
        torch = self._torch
        x, m = self._x[:b], self._m[:b]
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):     # warm-up outside the capture (cuDNN picks its kernels here)
            for _ in range(2):
                self._forward(net, x, m)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            probs, values = self._forward(net, x, m)
        self._pool = graph.pool()
        self._graphs[b] = (graph, probs, values)
        return self._graphs[b]

    def evaluate(self, net, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Forward the gathered batch of ``n`` states; returns views into the pinned outputs."""
        torch, dev = self._torch, self.device
        if self.graphs:
            self._x[:n].copy_(self._obs[:n], non_blocking=True)
            self._m[:n].copy_(self._mask[:n], non_blocking=True)
            b = -(-n // self.GRAPH_BUCKET) * self.GRAPH_BUCKET
            graph, probs, values = self._graphs.get(b) or self._capture(net, b)
            graph.replay()
            probs, values = probs[:n], values[:n]
        else:
            x = self._obs[:n].to(dev, non_blocking=True)
            m = self._mask[:n].to(dev, non_blocking=True)
            probs, values = self._forward(net, x, m)
        self._priors[:n].copy_(probs, non_blocking=True)
        self._values[:n].copy_(values, non_blocking=True)
        if dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        return self._priors.numpy()[:n], self._values.numpy()[:n]


class InferenceServer:
    def __init__(self, endpoint: ServerEndpoint, net, version: int = 0, max_requests: int = 64,
                 max_wait: float = 0.002, device: str = "cpu", per_row: bool = False,
                 store: ParameterStore | None = None, slot: int | None = None,
                 max_version_lag: int | None = None, graphs: bool = False, bf16: bool = False):
        import torch
        self.ep, self.net, self.version = endpoint, net, version
        self.max_requests, self.max_wait, self.device = max_requests, max_wait, device
        self.per_row = per_row  # evaluate one state at a time (bit-identical to the serial evaluator; tests)
        self.store, self.slot, self.max_version_lag = store, slot, max_version_lag
        self.dtype = torch.bfloat16 if bf16 else torch.float32
        self.net.to(device=device, dtype=self.dtype).eval()
        self.stats = Stats(SERVER_SECTIONS, SERVER_COUNTERS, LAG_STATES)
        self.latest = version             # the store's newest version as last read
        self._torch = torch
        self.staging = Staging(device, graphs=graphs, dtype=self.dtype) \
            if torch.device(device).type == "cuda" and not per_row else None
        self._report()

    def _evaluate(self, obs: np.ndarray, mask: np.ndarray):
        with self.stats.time("eval"):
            if self.per_row:
                out = [self.net.predict(o, m) for o, m in zip(obs, mask)]
                priors, values = np.stack([p for p, _ in out]), np.array([v for _, v in out], dtype=np.float32)
            elif self.staging is not None:
                priors, values = self.staging.evaluate(self.net, len(obs))   # obs/mask are its gathered views
            else:
                priors, values = self.net.predict_batch(obs, mask)
        self.stats.count("rounds")
        self.stats.count("states", len(obs))
        return priors, values

    def step(self) -> int:
        """One round; returns states served (0 if nothing was waiting within ``max_wait``)."""
        with self.stats.time("io") as sec:        # eval nests inside and is excluded from io
            n = serve_once(self.ep, self._evaluate, self.version, self.max_requests, self.max_wait,
                           **({"gather": self.staging.gather} if self.staging is not None else {}))
            if n == 0:
                sec.rename("idle")
                self.stats.count("empty")
        if n:
            self.stats.shift("io", "idle", self.ep.waited)   # blocked before the first request: starvation, not io
            if self.store is not None:
                self.latest = self.store.version   # what was published while the round ran
            self.stats.count("lag_states", n * self.lag)
        return n

    @property
    def lag(self) -> int:
        """Versions between the store's newest, as last read, and what we serve."""
        return max(0, self.latest - self.version)

    def _track_lag(self) -> None:
        bucket = min(self.lag, len(LAG_STATES) - 1)
        for i, name in enumerate(LAG_STATES):
            self.stats.state(name, i == bucket)

    def serve(self, stop, reporter: Reporter | None = None) -> Stats:
        """Rounds until ``stop()``; ``reporter`` (optional) emits a snapshot every period."""
        rep = reporter or Reporter(None, "server", 0)
        with self.stats.run():
            while not stop():
                rep.maybe(self.snapshot)
                self.maybe_reload()
                self.wait_version_lag_bound(stop)
                self.step()
                self._track_lag()
            for name in LAG_STATES:
                self.stats.state(name, False)         # close the open one: its seconds belong to this run
        rep.final(self.snapshot)
        return self.stats

    def snapshot(self) -> dict:
        d = self.stats.snapshot()
        d.update(version=self.version, lag=self.lag)
        return d

    # ------------------------------------------------------------- weights
    def load(self, path: str) -> int:
        """Swap in the weights at ``path``; the version comes from the file."""
        from agents.network import PolicyValueNet
        net = PolicyValueNet.load(path)
        self.version = version_of(net)
        if self.staging is not None and self.staging.graphs:
            self.net.load_state_dict(net.state_dict())     # in place: the captured graphs read these tensors
        else:
            self.net = net.to(device=self.device, dtype=self.dtype).eval()
        self._report()
        return self.version

    def maybe_reload(self) -> bool:
        """Pull: load the store's newest version if it is newer than ours (batch boundary). On shared
        storage across nodes a just-published file can lag the board's version on this node (a cached
        mount uploads in the background): then keep serving what we have and try again next round."""
        if self.store is None:
            return False
        self.latest = self.store.version
        if self.latest <= self.version:
            return False
        path = self.store.path(self.latest)
        if not path.exists():
            self.stats.count("not_visible")
            return False
        with self.stats.time("reload"):
            self.load(str(path))
        self.stats.count("reloads")
        return True

    def behind(self) -> int:
        """Versions between the store's newest and what we serve (0 without a store)."""
        if self.store is None:
            return 0
        self.latest = self.store.version
        return self.lag

    def wait_version_lag_bound(self, stop, poll: float = 0.01) -> None:
        """Generation bound: refuse to serve while more than ``max_version_lag`` behind."""
        if self.max_version_lag is None:
            return
        with self.stats.time("version_lag_wait"):         # the reloads it triggers are booked as reload
            while self.behind() > self.max_version_lag and not stop():
                if not self.maybe_reload():
                    time.sleep(poll)

    def _report(self) -> None:
        if self.store is not None and self.slot is not None:
            self.store.report_loaded(self.slot, self.version)


def run_server_process(endpoint: ServerEndpoint, net_path: str | None, stop_event, max_requests: int = 64,
                       max_wait: float = 0.002, device: str = "cpu", threads: int = 1,
                       per_row: bool = False, version: int = 0, stats_queue=None,
                       store: ParameterStore | None = None, slot: int | None = None,
                       max_version_lag: int | None = None, report_queue=None, report_every: float = 1.0,
                       server_id: int = 0, graphs: bool = False, bf16: bool = False):
    """Process entry point. Weights from ``net_path`` (version ``version``) or, with a ``store``
    and no path, the store's newest version; the store is polled between rounds either way.
    ``stats_queue`` gets the final stats snapshot; ``report_queue`` periodic ``Snapshot``s."""
    import torch
    torch.set_num_threads(threads)
    from agents.network import PolicyValueNet
    if net_path is None:
        net, version = store.load()
    else:
        net = PolicyValueNet.load(net_path)
    server = InferenceServer(endpoint, net, version, max_requests, max_wait, device, per_row, store, slot,
                             max_version_lag, graphs, bf16)
    if report_queue is not None:
        report_queue.put(hello("server", server_id, device))
    stats = server.serve(stop_event.is_set, Reporter(report_queue, "server", server_id, report_every))
    if stats_queue is not None:
        stats_queue.put(stats.snapshot())
