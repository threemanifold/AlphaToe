"""Advanced 4: what things cost (the numbers behind every design decision).

THE POINT
---------
Ray's abstractions are uniform, their costs are not. Before designing a protocol between
roles you want rough numbers for this machine:

- a remote call (task or actor method) round trip: tens to hundreds of microseconds,
  versus ~0.1 us for a local function call. Hence: batch many items per call.
- a Ray Queue put/get: it is an actor call underneath, so the same order.
- object transfer: small values travel inline with the call; large values (>100 KB) go
  through the shared-memory object store, cost scales with size, and numpy reads are
  zero-copy within a node. Across nodes, add network time.
- `ray.wait(timeout=0)`: a cheap local check; fine to call in a loop.

This file is step 1 of docs/ray_plan.md ("install and baseline"). Run it on the laptop and
on any box you train on, and keep the table.
"""

import statistics
import time

import numpy as np
import ray
from _common import check, run
from ray.util.queue import Queue


def measure(fn, repeats=200, warmup=20):
    """Median and p90 seconds of fn() over `repeats` runs."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return statistics.median(samples), samples[int(0.9 * len(samples))]


def row(label, med, p90):
    print(f"  {label:54s} median {med * 1e6:9.1f} us   p90 {p90 * 1e6:9.1f} us")


@ray.remote
def noop(x=None):
    return None


@ray.remote
class Echo:
    def echo(self, x=None):
        return x

    def size(self, x):
        return x.nbytes


@ray.remote
class AsyncEcho:
    async def echo(self, x=None):
        return x


# --------------------------------------------------------------------------- examples


def example_1_call_overheads():
    """Round trip of the basic operations."""
    e, a = Echo.remote(), AsyncEcho.remote()
    ray.get([e.echo.remote(), a.echo.remote()])
    local_ref = ray.put(1)
    done_ref = noop.remote()
    ray.get(done_ref)

    row("local python call", *measure(lambda: (lambda: None)()))
    row("ray.get of an existing small object", *measure(lambda: ray.get(local_ref)))
    row("ray.wait(timeout=0) on a finished ref", *measure(lambda: ray.wait([done_ref], timeout=0)))
    row("task: noop.remote() + get", *measure(lambda: ray.get(noop.remote())))
    row("actor call + get", *measure(lambda: ray.get(e.echo.remote())))
    row("async actor call + get", *measure(lambda: ray.get(a.echo.remote())))
    row("100 actor calls, one get (per call)",
        *[t / 100 for t in measure(lambda: ray.get([e.echo.remote() for _ in range(100)]), repeats=30)])


def example_2_queue():
    """Ray Queue put+get, single items vs batches."""
    q = Queue()
    row("queue put + get, 1 item", *measure(lambda: (q.put(1), q.get())))
    items = list(range(100))
    row("queue put_nowait_batch + get_nowait_batch, 100 items",
        *measure(lambda: (q.put_nowait_batch(items), q.get_nowait_batch(100)), repeats=100))
    q.shutdown()


def example_3_transfer_sizes():
    """Sending arrays of growing size to an actor (and getting a small answer back)."""
    e = Echo.remote()
    ray.get(e.echo.remote())
    for nbytes in (1_000, 100_000, 1_000_000, 10_000_000, 100_000_000):
        arr = np.ones(nbytes // 8)
        repeats = 50 if nbytes <= 1_000_000 else 10
        med, p90 = measure(lambda: ray.get(e.size.remote(arr)), repeats=repeats, warmup=3)
        print(f"  {nbytes / 1e6:8.3f} MB by value to an actor: median {med * 1e3:8.2f} ms"
              f"   ({nbytes / med / 1e9:5.2f} GB/s)")
    big = ray.put(np.ones(100_000_000 // 8))
    med, _ = measure(lambda: ray.get(e.size.remote(big)), repeats=20, warmup=3)
    print(f"  100 MB already in the store, pass the ref: median {med * 1e3:8.2f} ms (zero-copy)")


# --------------------------------------------------------------------------- extensions


def ex_1_your_request_batch():
    """Measure the round trip of a request batch shaped like the real server's."""
    raise NotImplementedError

    # Fill in the shape and dtype of one server round in the AlphaZero runtime, e.g.
    # G games x encoded-state planes for the request, G x (policy + value) for the reply.
    request = np.zeros(..., dtype=...)
    reply = np.zeros(..., dtype=...)

    @ray.remote
    class FakeServer:
        def __init__(self, reply):
            self.reply = reply

        def infer(self, batch):
            return self.reply

    s = FakeServer.remote(reply)
    med, p90 = measure(lambda: ray.get(s.infer.remote(request)))
    row(f"request {request.nbytes / 1e3:.0f} KB -> reply {reply.nbytes / 1e3:.0f} KB", med, p90)
    check(med > 0, "measured nothing")


EXAMPLES = [example_1_call_overheads, example_2_queue, example_3_transfer_sizes]
EXERCISES = [ex_1_your_request_batch]

if __name__ == "__main__":
    ray.init(num_cpus=4)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
