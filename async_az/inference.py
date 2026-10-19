"""
Inference server (step 3): loops over ``serve_once`` with a policy-value network.

Takes whatever requests are waiting (up to ``max_requests``, waiting at most ``max_wait`` s
for the first), evaluates them as one batch, replies with the weight ``version``. Never
waits on an actor. ``device`` is a parameter; CPU for now.

Weights: ``load(path)`` takes the version from inside the file (a ``ParameterStore`` wrote
it); with a ``store``, ``maybe_reload()`` runs between rounds and pulls a newer version at
that batch boundary, then reports what it serves in its store ``slot``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .params import ParameterStore, version_of
from .transport import ServerEndpoint, serve_once


@dataclass
class ServerStats:
    rounds: int = 0
    states: int = 0
    requests: int = 0
    t_total: float = 0.0
    t_eval: float = 0.0     # forward pass
    t_io: float = 0.0       # rest of a non-empty round: take (unpickle) + split + reply (pickle)
    t_idle: float = 0.0     # rounds that found nothing waiting

    @property
    def mean_batch(self) -> float:
        return self.states / self.rounds if self.rounds else 0.0


class InferenceServer:
    def __init__(self, endpoint: ServerEndpoint, net, version: int = 0, max_requests: int = 64,
                 max_wait: float = 0.002, device: str = "cpu", per_row: bool = False,
                 store: ParameterStore | None = None, slot: int | None = None):
        import torch
        self.ep, self.net, self.version = endpoint, net, version
        self.max_requests, self.max_wait, self.device = max_requests, max_wait, device
        self.per_row = per_row  # evaluate one state at a time (bit-identical to the serial evaluator; tests)
        self.store, self.slot = store, slot
        self.net.to(device).eval()
        self.stats = ServerStats()
        self._torch = torch
        self._report()

    def _evaluate(self, obs: np.ndarray, mask: np.ndarray):
        t = time.time()
        if self.per_row:
            out = [self.net.predict(o, m) for o, m in zip(obs, mask)]
            priors, values = np.stack([p for p, _ in out]), np.array([v for _, v in out], dtype=np.float32)
        else:
            priors, values = self.net.predict_batch(obs, mask)
        self.stats.t_eval += time.time() - t
        self.stats.rounds += 1
        self.stats.states += len(obs)
        return priors, values

    def step(self) -> int:
        """One round; returns states served (0 if nothing was waiting within ``max_wait``)."""
        t = time.time()
        e0 = self.stats.t_eval
        n = serve_once(self.ep, self._evaluate, self.version, self.max_requests, self.max_wait)
        dt = time.time() - t
        if n == 0:
            self.stats.t_idle += dt
        else:
            self.stats.t_io += dt - (self.stats.t_eval - e0)
        return n

    def serve(self, stop) -> ServerStats:
        t0 = time.time()
        while not stop():
            self.maybe_reload()
            self.step()
        self.stats.t_total += time.time() - t0
        return self.stats

    # ------------------------------------------------------------- weights
    def load(self, path: str) -> int:
        """Swap in the weights at ``path``; the version comes from the file."""
        from agents.network import PolicyValueNet
        net = PolicyValueNet.load(path)
        self.version = version_of(net)
        self.net = net.to(self.device).eval()
        self._report()
        return self.version

    def maybe_reload(self) -> bool:
        """Pull: load the store's newest version if it is newer than ours (batch boundary)."""
        if self.store is None or self.store.version <= self.version:
            return False
        self.load(str(self.store.path(self.store.version)))
        return True

    def _report(self) -> None:
        if self.store is not None and self.slot is not None:
            self.store.report_loaded(self.slot, self.version)


def run_server_process(endpoint: ServerEndpoint, net_path: str | None, stop_event, max_requests: int = 64,
                       max_wait: float = 0.002, device: str = "cpu", threads: int = 1,
                       per_row: bool = False, version: int = 0, stats_queue=None,
                       store: ParameterStore | None = None, slot: int | None = None):
    """Process entry point. Weights from ``net_path`` (version ``version``) or, with a ``store``
    and no path, the store's newest version; the store is polled between rounds either way."""
    import torch
    torch.set_num_threads(threads)
    from agents.network import PolicyValueNet
    if net_path is None:
        net, version = store.load()
    else:
        net = PolicyValueNet.load(net_path)
    server = InferenceServer(endpoint, net, version, max_requests, max_wait, device, per_row, store, slot)
    stats = server.serve(stop_event.is_set)
    if stats_queue is not None:
        stats_queue.put(stats)
