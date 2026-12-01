"""
Ray primitive costs on one machine, no game, no network (step 1 of ``docs/ray_plan.md``): what
the Ray runtime will pay per operation, next to ``transport_bench.py``'s numbers for the
multiprocessing primitives it replaces.

    call     actor method round trip with a tiny argument (a cached flag / version read)
    wait0    ``ray.wait([pending], timeout=0)``: the liveness check
    direct   actor method call carrying a 24-state request (uint8 obs + mask, Ultimate, G48 K2)
             and returning a response-sized answer; sequential, and with K requests in flight
             (one actor with K groups against one server, if the link were direct actor calls)
    queue    ``ray.util.queue.Queue``: P producer actors put the request, C consumer actors
             take it from one shared queue (the layout of the ``queue`` transport), msgs/s
    store    ``ray.put`` + ``ray.get`` of the request and of a 4 MB array (Ray inlines small
             arguments into the call and puts large ones in the object store)

    uv run python -m analysis.async_az.ray_bench

Findings (2026-10-26, Ray 2.59.0, 14-core M4 Pro; ``transport_bench.py`` numbers in brackets):
init 7.6 s, shutdown 1.5 s. Actor call 170 us sequential, 44 us pipelined (22.7k calls/s);
``ray.wait(timeout=0)`` 2 us. A 24-state request as a direct actor call: 306 us round trip,
9.1k requests/s with 8 in flight. Object store put + get: 219 us for the request, 918 us for
4 MB. ``ray.util.queue.Queue`` on one shared queue: 2.2k msgs/s with one producer [mp queue
84k], flat at 1.9k with 4 or 8 producers [8k], 2.7k with 8 producers and 2 consumers; the queue
actor is one thread, so the producers' puts just stretch (0.5 ms alone, 3.3 ms at 8). So the
Ray queue is the slowest link by far: at two operations per request its ceiling is about 1k
requests/s, i.e. ~25k states/s for the whole system, and direct actor calls are 5-8x faster.
Expected and accepted for "make it work" (``ray_plan.md``); the direct-call path is the
measured candidate for the optimisation discussion after step 7.

Ray workers and ``uv run``: Ray 2.59 detects a driver started by ``uv run`` and starts its
workers through ``uv run`` too (``RAY_ENABLE_UV_RUN_RUNTIME_ENV``); on this laptop those
workers fail with ``No module named 'ray'`` (also with ``--directory``), and the first actor
call hangs forever. Switched off here before ``import ray``: the workers then run the venv's
own interpreter, which is what we want on every machine anyway.
"""
from __future__ import annotations

import os

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import argparse
import pickle
import time
from collections import deque

import numpy as np
import ray
from ray.util.queue import Empty, Full, Queue


@ray.remote
class Echo:
    def ping(self) -> int:
        return 1

    def evaluate(self, obs: np.ndarray, mask: np.ndarray):
        n = len(obs)
        return np.zeros((n, mask.shape[1]), np.float32), np.zeros(n, np.float32)

    def sleep(self, s: float) -> None:
        time.sleep(s)


@ray.remote
class Producer:
    def run(self, q: Queue, payload, secs: float) -> int:
        """Put for ``secs``; a bounded put, so a full queue cannot hold the producer past the end."""
        t_end, n = time.time() + secs, 0
        while time.time() < t_end:
            try:
                q.put(payload, timeout=0.5)
                n += 1
            except Full:
                pass
        return n


@ray.remote
class Consumer:
    def run(self, q: Queue, secs: float) -> int:
        """Count the gets of the first ``secs``, then keep draining one more second so no
        producer is left blocked on a full queue."""
        t_end, n = time.time() + secs, 0
        while time.time() < t_end + 1.0:
            try:
                q.get(timeout=0.05)
                n += time.time() < t_end
            except Empty:
                pass
        return n


def us(seconds: float, n: int) -> str:
    return f"{1e6 * seconds / n:7.0f} us"


def bench_call(a, n: int = 2000) -> None:
    ray.get(a.ping.remote())
    t = time.perf_counter()
    for _ in range(n):
        ray.get(a.ping.remote())
    seq = time.perf_counter() - t
    t = time.perf_counter()
    ray.get([a.ping.remote() for _ in range(n)])
    pipe = time.perf_counter() - t
    print(f"call    tiny argument, sequential: {us(seq, n)} / call; {n} submitted then collected: "
          f"{n / pipe:8.0f} calls/s")


def bench_wait0(a, n: int = 2000) -> None:
    ref = a.sleep.remote(2.0)
    t = time.perf_counter()
    for _ in range(n):
        ray.wait([ref], timeout=0)
    dt = time.perf_counter() - t
    ray.get(ref)
    print(f"wait0   ray.wait(timeout=0) on a pending ref: {us(dt, n)} / call")


def bench_direct(a, obs, mask, n: int = 1000) -> None:
    ray.get(a.evaluate.remote(obs, mask))
    t = time.perf_counter()
    for _ in range(n):
        ray.get(a.evaluate.remote(obs, mask))
    seq = time.perf_counter() - t
    print(f"direct  24-state request -> response, sequential: {us(seq, n)} / round trip")
    for k in (2, 8):
        refs: deque = deque()
        t = time.perf_counter()
        for _ in range(n):
            refs.append(a.evaluate.remote(obs, mask))
            if len(refs) == k:
                ray.get(refs.popleft())
        ray.get(list(refs))
        dt = time.perf_counter() - t
        print(f"direct  {k} in flight: {n / dt:8.0f} requests/s ({us(dt, n)} each)")


def bench_queue(payload, shapes: list[str], secs: float = 4.0) -> None:
    for shape in shapes:
        n_prod, n_cons = (int(x) for x in shape.split("x"))
        q = Queue(maxsize=256)
        cs = [Consumer.remote() for _ in range(n_cons)]
        ps = [Producer.remote() for _ in range(n_prod)]
        got = [c.run.remote(q, secs) for c in cs]
        put = [p.run.remote(q, payload, secs) for p in ps]
        n_got, n_put = sum(ray.get(got)), sum(ray.get(put))
        q.shutdown()
        for x in cs + ps:
            ray.kill(x)
        print(f"queue   uint8 request producers={n_prod} consumers={n_cons}: {n_got / secs:8.0f} msgs/s "
              f"({1e6 * secs * n_prod / max(n_put, 1):5.0f} us per put on the producer side)")


def bench_store(obs, mask, n: int = 500) -> None:
    big = np.zeros(1 << 20, np.float32)       # 4 MB
    for name, x, reps in (("24-state request", (obs, mask), n), ("4 MB array", big, 50)):
        t = time.perf_counter()
        for _ in range(reps):
            ray.get(ray.put(x))
        dt = time.perf_counter() - t
        print(f"store   put + get, {name}: {us(dt, reps)} / round trip")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["1x1", "4x1", "8x1", "8x2"], help="producersxconsumers")
    args = ap.parse_args(argv)
    obs, mask = np.zeros((24, 5, 9, 9), np.uint8), np.zeros((24, 81), bool)   # Ultimate, G48 K2: 24 states
    payload = dict(obs=obs, mask=mask)
    t = time.perf_counter()
    ray.init(include_dashboard=False, logging_level="ERROR")
    print(f"ray {ray.__version__}: init {time.perf_counter() - t:.1f}s, "
          f"{int(ray.cluster_resources().get('CPU', 0))} CPUs; uint8 request {len(pickle.dumps(payload))} bytes")
    a = Echo.remote()
    bench_call(a)
    bench_wait0(a)
    bench_direct(a, obs, mask)
    bench_store(obs, mask)
    bench_queue(payload, args.shapes)
    t = time.perf_counter()
    ray.shutdown()
    print(f"shutdown {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
