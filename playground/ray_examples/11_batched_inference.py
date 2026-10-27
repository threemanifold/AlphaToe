"""Advanced 2: a batching inference server (lessons 4, 5 and 8 together).

THE PATTERN
-----------
Many self-play clients each need one network evaluation at a time. Evaluating them one by
one wastes the accelerator: a forward pass on 1 position costs almost as much as on 64.
So an *inference server* actor collects requests from all clients into batches.

The server is an ASYNC actor (lesson 5), which is what makes this possible:

    async def infer(self, x):            # one call per request, many in flight at once
        fut = loop.create_future()
        self.pending.put_nowait((x, fut)) # hand the request to the batching loop
        return await fut                  # suspend until the loop fills in the answer

A background coroutine, `_batch_loop`, takes up to `max_batch` pending requests (waiting at
most `max_wait` seconds for the batch to fill), runs ONE forward pass, and resolves every
future. The model call runs in a thread (`asyncio.to_thread`) so that new requests keep
arriving and queueing while the "GPU" is busy: the next batch is then already waiting.

Here the network is a small numpy MLP plus a fixed 2 ms per call, standing in for kernel
launch / transfer overhead. That fixed cost is what batching amortizes.

Clients are plain actors. Each runs G "games" at once: it submits G requests, waits for all
of them, and repeats; exactly the shape of a self-play actor with G parallel games.

Watch the numbers in example 2: past a point, more clients stop helping, because each
request is its own actor call and the per-call overhead (~0.1 ms) caps the server. ex_2
fixes that by changing the protocol, not the server loop.

On exit you may see "Task was destroyed but it is pending!": that is the batching loop
being torn down with its actor, harmless here.
"""

import asyncio
import time
from collections import Counter

import numpy as np
import ray
from _common import check, run

IN, HIDDEN, OUT = 64, 256, 10
CALL_OVERHEAD = 0.002


def make_weights(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((IN, HIDDEN)) * 0.1, rng.standard_normal((HIDDEN, OUT)) * 0.1


def forward(weights, xs):
    time.sleep(CALL_OVERHEAD)  # fixed cost per call, whatever the batch size
    w1, w2 = weights
    return np.maximum(xs @ w1, 0) @ w2


@ray.remote
class NaiveServer:
    """One forward pass per request, one request at a time."""

    def __init__(self, weights):
        self.weights = weights

    def infer(self, x):
        return forward(self.weights, x[None])[0]

    def stats(self):
        return {}


class BatchingServerImpl:
    def __init__(self, weights, max_batch=64, max_wait=0.001):
        self.weights = weights
        self.max_batch, self.max_wait = max_batch, max_wait
        self.pending = None  # created lazily, inside the actor's event loop
        self.batch_sizes = Counter()

    async def infer(self, x):
        if self.pending is None:
            self.pending = asyncio.Queue()
            asyncio.get_running_loop().create_task(self._batch_loop())
        fut = asyncio.get_running_loop().create_future()
        self.pending.put_nowait((x, fut))
        return await fut

    async def _batch_loop(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.pending.get()]  # wait for at least one request
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.pending.get(), remaining))
                except TimeoutError:
                    break
            xs = np.stack([x for x, _ in batch])
            ys = await asyncio.to_thread(forward, self.weights, xs)
            for (_, fut), y in zip(batch, ys):
                fut.set_result(y)
            self.batch_sizes[len(batch)] += 1

    def stats(self):
        n = sum(self.batch_sizes.values())
        mean = sum(k * v for k, v in self.batch_sizes.items()) / max(n, 1)
        return {"forward_calls": n, "mean_batch": round(mean, 1)}


# Keeping the plain class around lets ex_1 subclass it. `ray.remote(cls)` is the same
# as decorating it.
BatchingServer = ray.remote(BatchingServerImpl)


@ray.remote
class Client:
    def __init__(self, server, games, seed):
        self.server, self.games = server, games
        self.rng = np.random.default_rng(seed)

    def play(self, steps):
        """Every step: one request per game, wait for all answers."""
        for _ in range(steps):
            xs = self.rng.standard_normal((self.games, IN))
            ray.get([self.server.infer.remote(x) for x in xs])
        return steps * self.games


def benchmark(server, n_clients=8, games=16, steps=20):
    clients = [Client.remote(server, games, seed) for seed in range(n_clients)]
    ray.get([c.play.remote(1) for c in clients])  # warm-up: all actors started
    t0 = time.perf_counter()
    evaluated = sum(ray.get([c.play.remote(steps) for c in clients]))
    elapsed = time.perf_counter() - t0
    for c in clients:
        ray.kill(c)
    return evaluated / elapsed, ray.get(server.stats.remote())


# --------------------------------------------------------------------------- examples


def example_1_naive_vs_batched():
    """Throughput of 8 clients x 16 games against a naive and a batching server."""
    weights = ray.put(make_weights())
    for name, server in [
        ("naive", NaiveServer.remote(weights)),
        ("batching", BatchingServer.remote(weights)),
    ]:
        rate, stats = benchmark(server)
        print(f"  {name:9s} {rate:8.0f} evals/s  {stats}")


def example_2_batch_size_follows_load():
    """The batch size adapts to how many requests are in flight."""
    weights = ray.put(make_weights())
    for n_clients, games in [(1, 1), (2, 8), (8, 16), (16, 32)]:
        server = BatchingServer.remote(weights, max_batch=256)
        rate, stats = benchmark(server, n_clients=n_clients, games=games, steps=10)
        print(f"  {n_clients:2d} clients x {games:2d} games: {rate:8.0f} evals/s  {stats}")
        ray.kill(server)


# --------------------------------------------------------------------------- extensions


def ex_1_hot_swap_weights():
    """Give BatchingServer a set_weights method; clients see the new version without restarting."""
    raise NotImplementedError

    @ray.remote
    class VersionedServer(BatchingServerImpl):
        def __init__(self, weights):
            super().__init__(weights)
            self.version = 0

        async def set_weights(self, boxed_ref, version):
            ...  # unbox, fetch the weights (await, do not block the loop), store both

        def get_version(self):
            return self.version

    server = VersionedServer.remote(ray.put(make_weights(seed=0)))
    x = np.ones(IN)
    before = ray.get(server.infer.remote(x))
    ray.get(server.set_weights.remote([ray.put(make_weights(seed=1))], 1))
    after = ray.get(server.infer.remote(x))

    check(ray.get(server.get_version.remote()) == 1, "version not updated")
    check(np.allclose(after, forward(make_weights(seed=1), x[None])[0]), "new weights not used")
    check(not np.allclose(before, after), "outputs did not change")


def ex_2_one_call_per_client_step():
    """Beat per-request calls: send a client's G positions in ONE remote call."""
    raise NotImplementedError

    # Example 2 plateaus around a few thousand evals/s however many clients there are: every
    # request is a separate actor call, and the server's per-call overhead becomes the
    # bottleneck, not the forward pass. Fix it on the protocol side.

    @ray.remote
    class ManyServer(BatchingServerImpl):
        async def infer_many(self, xs):
            ...  # submit every row of xs to the batching loop like infer() does, then
            #      await them all (asyncio.gather) and return np.stack of the answers

    @ray.remote
    class ManyClient:
        def __init__(self, server, games, seed):
            self.server, self.games = server, games
            self.rng = np.random.default_rng(seed)

        def play(self, steps):
            for _ in range(steps):
                xs = self.rng.standard_normal((self.games, IN))
                ys = ...  # one call to infer_many
                assert ys.shape == (self.games, OUT)
            return steps * self.games

    weights = ray.put(make_weights())
    per_request, _ = benchmark(BatchingServer.remote(weights), n_clients=16, games=32, steps=10)

    server = ManyServer.remote(weights, max_batch=1024)
    clients = [ManyClient.remote(server, 32, s) for s in range(16)]
    ray.get([c.play.remote(1) for c in clients])
    t0 = time.perf_counter()
    rate = sum(ray.get([c.play.remote(10) for c in clients])) / (time.perf_counter() - t0)
    print(f"  per request: {per_request:.0f} evals/s, one call per step: {rate:.0f} evals/s"
          f"  {ray.get(server.stats.remote())}")
    check(rate > 3 * per_request, "expected at least a 3x speed-up")


EXAMPLES = [example_1_naive_vs_batched, example_2_batch_size_follows_load]
EXERCISES = [ex_1_hot_swap_weights, ex_2_one_call_per_client_step]

if __name__ == "__main__":
    ray.init(num_cpus=12)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
