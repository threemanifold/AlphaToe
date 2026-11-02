"""Lesson 5: concurrency inside an actor (async actors, threaded actors, actor pools).

THE CONCEPT
-----------
A plain actor runs one method call at a time. That is simple and lock-free, but it means a
call that waits (for I/O, for another actor, for "the next request") blocks everything
else. Two ways to let calls overlap inside ONE actor:

1. Async actor: define methods with `async def`. Ray runs them on one asyncio event loop
   in the actor, so calls interleave at every `await`. Still a single thread, so there are
   no data races between awaits. ObjectRefs are awaitable: `value = await ref`.
   Never call blocking code (time.sleep, ray.get) inside an async method: it freezes the
   loop. Use `await asyncio.sleep(...)` and `await ref`.

2. Threaded actor: `Cls.options(max_concurrency=N).remote()` on a normal (sync) actor runs
   up to N calls at once on a thread pool. Real threads, so shared state needs a lock.

`max_concurrency` also caps async actors (default 1000 concurrent calls).

For spreading many independent calls over several identical actors, `ray.util.ActorPool`
does the bookkeeping: `pool.map(lambda a, v: a.method.remote(v), values)`.

Why this matters for us: an inference server is an actor whose `infer` method must wait
for other requests to arrive so it can batch them. Only a concurrent actor can do that.
"""

import asyncio
import threading  # for ex_2
import time

import ray
from _common import check, run, timer
from ray.util import ActorPool

# --------------------------------------------------------------------------- examples


@ray.remote
class AsyncSleeper:
    async def nap(self, s):
        await asyncio.sleep(s)
        return s


@ray.remote
class SyncSleeper:
    def nap(self, s):
        time.sleep(s)
        return s


def example_1_async_actor():
    """10 calls of 0.3 s on one async actor overlap; on a sync actor they queue up."""
    a, s = AsyncSleeper.remote(), SyncSleeper.remote()
    ray.get([a.nap.remote(0), s.nap.remote(0)])
    with timer("async actor, 10 x 0.3 s"):
        ray.get([a.nap.remote(0.3) for _ in range(10)])
    with timer("sync actor, 10 x 0.3 s"):
        ray.get([s.nap.remote(0.3) for _ in range(10)])


def example_2_threaded_actor():
    """The same sync actor with max_concurrency=5 runs 5 calls at a time."""
    s = SyncSleeper.options(max_concurrency=5).remote()
    ray.get(s.nap.remote(0))
    with timer("threaded actor (5 threads), 10 x 0.3 s"):
        ray.get([s.nap.remote(0.3) for _ in range(10)])


@ray.remote
def slow_double(x):
    time.sleep(0.3)
    return 2 * x


@ray.remote
class Gatherer:
    async def gather(self, xs):
        # Awaiting refs from inside an async actor: launch tasks, await them together.
        refs = [slow_double.remote(x) for x in xs]
        return await asyncio.gather(*refs)

    async def gather_blocking(self, xs):
        # Same result, but ray.get freezes the event loop: other calls to this actor wait.
        refs = [slow_double.remote(x) for x in xs]
        return ray.get(refs)


def example_3_await_refs():
    """Inside an async method, `await ref` instead of ray.get; two calls overlap only with await."""
    g = Gatherer.remote()
    print("  ", ray.get(g.gather.remote([1, 2, 3, 4])))
    for method in ("gather", "gather_blocking"):
        with timer(f"two concurrent {method} calls, 0.3 s of tasks each"):
            print("  ", ray.get([getattr(g, method).remote([1, 2]), getattr(g, method).remote([3, 4])]))


@ray.remote
class Mailbox:
    """get() waits until somebody calls put(); only possible because calls overlap."""

    def __init__(self):
        self.q = asyncio.Queue()

    async def put(self, x):
        await self.q.put(x)

    async def get(self):
        return await self.q.get()


def example_4_waiting_for_another_call():
    """An async actor method can wait for a *different* call to the same actor."""
    box = Mailbox.remote()
    pending = box.get.remote()  # would deadlock a sync actor
    time.sleep(0.3)
    print("  get() still pending:", not ray.wait([pending], timeout=0)[0])
    box.put.remote("hello")
    print("  get() returned:", ray.get(pending))


@ray.remote
class Doubler:
    def double(self, x):
        time.sleep(0.1)
        return 2 * x


def example_5_actor_pool():
    """ActorPool spreads work over identical actors and yields results in order."""
    actors = [Doubler.remote() for _ in range(4)]
    ray.get([a.double.remote(0) for a in actors])  # wait until all four have started
    pool = ActorPool(actors)
    with timer("12 items over 4 actors"):
        print("  ", list(pool.map(lambda actor, v: actor.double.remote(v), range(12))))


# --------------------------------------------------------------------------- exercises


def ex_1_async_fetcher():
    """An async actor 'fetches' 20 URLs (simulated 0.5 s each) in about 0.5 s total."""
    @ray.remote
    class Fetcher:
        async def fetch(self, url):
            #time.sleep(0.5)
            await asyncio.sleep(0.5)  # simulate network latency with 0.5 s (non-blocking!), return len(url)
            return len(url)

    f = Fetcher.remote()
    urls = [f"https://example.com/{i}" for i in range(20)]
    t0 = time.perf_counter()
    lengths = ray.get([f.fetch.remote(u) for u in urls])
    elapsed = time.perf_counter() - t0

    check(lengths == [len(u) for u in urls], "wrong lengths")
    check(elapsed < 1.5, f"took {elapsed:.2f} s; is something blocking the event loop?")


def ex_2_threaded_counter_needs_a_lock():
    """A threaded actor whose counter stays exact under 8 concurrent threads."""
    @ray.remote
    class SafeCounter:
        def __init__(self):
            self.n = 0
            self.lock = threading.Lock()  # a lock

        def add_many(self, k):
            for _ in range(k):
                # Read-modify-write with a pause in between: without a lock, threads
                # overwrite each other's updates.
                # protect the next three lines
                with self.lock:
                    v = self.n
                    time.sleep(0) # for the exercise, GIL is released with sleep
                    self.n = v + 1

        def get(self):
            return self.n

    c = SafeCounter.options(max_concurrency=8).remote()  # SafeCounter with 8 concurrent threads
    ray.get([c.add_many.remote(2000) for _ in range(8)])
    check(ray.get(c.get.remote()) == 16000, f"lost updates: {ray.get(c.get.remote())}")


def ex_3_actor_pool_unordered():
    """Use ActorPool.map_unordered and check results come back fastest-first."""
    @ray.remote
    class Napper:
        def nap(self, s):
            time.sleep(s)
            return s

    pool = ActorPool([Napper.remote() for _ in range(4)])  # 4 Nappers
    durations = [0.8, 0.2, 0.6, 0.4]
    out = list(pool.map_unordered(lambda actor, duration: actor.nap.remote(duration), durations))  # pool.map_unordered over durations

    check(out == sorted(durations), f"got {out}")


def ex_4_rendezvous():
    """An async Barrier actor: wait(n) returns only once n callers are waiting."""
    @ray.remote
    class Barrier:
        def __init__(self, parties):
            self.parties = parties
            self.arrived = 0
            self.event = asyncio.Event()

        async def wait(self):
            # count this arrival; the last one sets the event; everyone awaits it
            self.arrived += 1
            if self.arrived == self.parties:
                self.event.set()
            else:
                await self.event.wait()
            return self.arrived

    b = Barrier.remote(3)
    first_two = [b.wait.remote(), b.wait.remote()]
    time.sleep(0.3)
    check(ray.wait(first_two, timeout=0)[0] == [], "the barrier opened too early")
    third = b.wait.remote()
    check(ray.get(first_two + [third], timeout=5) == [3, 3, 3], "everyone should see 3")


EXAMPLES = [
    example_1_async_actor,
    example_2_threaded_actor,
    example_3_await_refs,
    example_4_waiting_for_another_call,
    example_5_actor_pool,
]
EXERCISES = [ex_1_async_fetcher, ex_2_threaded_counter_needs_a_lock, ex_3_actor_pool_unordered, ex_4_rendezvous]

if __name__ == "__main__":
    ray.init(num_cpus=8)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
