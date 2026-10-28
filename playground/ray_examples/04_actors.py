"""Lesson 4: actors (stateful workers).

THE CONCEPT
-----------
`@ray.remote` on a class makes an *actor class*. `Cls.remote(args)` starts a dedicated
worker process, runs `__init__` there, and returns an *actor handle*. Method calls on the
handle look like task calls and return ObjectRefs:

    @ray.remote
    class Counter:
        def __init__(self): self.n = 0
        def incr(self): self.n += 1; return self.n

    c = Counter.remote()
    ray.get(c.incr.remote())   # 1

Key properties:
- State lives in the actor's process for its whole life. This is where models, replay
  buffers, environments, connections go.
- By default an actor runs ONE method at a time, and calls from the same caller run in the
  order they were submitted. So actor state needs no locks. (Lesson 5 relaxes this.)
- Handles are serializable: pass them to tasks or other actors, and they all talk to the
  same actor.
- Named actors: `Cls.options(name="x").remote()` registers it; anyone in the cluster can
  `ray.get_actor("x")`. `get_if_exists=True` makes creation idempotent.
- Lifetime: an actor dies when every handle to it goes out of scope (or with
  `ray.kill(handle)`). `lifetime="detached"` keeps a named actor alive after the driver exits.
"""

from collections import deque
import os
import random
import time

import ray
from _common import check, run, timer

import numpy as np

# --------------------------------------------------------------------------- examples


@ray.remote
class Counter:
    def __init__(self, start=0):
        self.n = start
        self.pid = os.getpid()

    def incr(self, by=1):
        self.n += by
        return self.n

    def get(self):
        return self.n

    def where(self):
        return self.pid


def example_1_state_lives_in_the_actor():
    """An actor keeps state between calls, in its own process."""
    c = Counter.remote(start=10)
    refs = [c.incr.remote() for _ in range(5)]
    print("  results:", ray.get(refs), "(ordered: calls from one caller run in order)")
    print("  driver pid", os.getpid(), "actor pid", ray.get(c.where.remote()))


@ray.remote
def hammer(counter, times):
    for _ in range(times):
        counter.incr.remote()  # fire and forget
    return ray.get(counter.get.remote())


def example_2_handles_can_be_passed():
    """Several tasks share one actor through its handle; no lost updates, no locks."""
    c = Counter.remote()
    ray.get([hammer.remote(c, 1000) for _ in range(4)])
    print("  final count:", ray.get(c.get.remote()), "(4 tasks x 1000)")


def example_3_named_actors():
    """Register an actor by name, look it up from anywhere."""
    # Keep the creating handle! A named actor (unless detached) still dies when the
    # handle returned by .remote() goes out of scope.
    owner = Counter.options(name="global_counter").remote(start=100)
    handle = ray.get_actor("global_counter")
    print("  looked up by name, value:", ray.get(handle.incr.remote()))

    again = Counter.options(name="global_counter", get_if_exists=True).remote()
    print("  get_if_exists returned the same actor:", ray.get(again.get.remote()))
    ray.kill(owner)


@ray.remote
class Sleeper:
    def nap(self, s):
        time.sleep(s)
        return os.getpid()


def example_4_one_method_at_a_time():
    """A plain actor is sequential: 4 naps of 0.3 s take 1.2 s on one actor."""
    a = Sleeper.remote()
    ray.get(a.nap.remote(0))  # wait for the actor to start, so we time only the naps
    t0 = time.perf_counter()
    pids = ray.get([a.nap.remote(0.3) for _ in range(4)])
    print(pids)
    print(f"  one actor: {time.perf_counter() - t0:.2f} s")

    many = [Sleeper.remote() for _ in range(4)]
    ray.get([m.nap.remote(0) for m in many])
    t0 = time.perf_counter()
    pids = ray.get([m.nap.remote(0.3) for m in many])
    print(pids)
    print(f"  four actors: {time.perf_counter() - t0:.2f} s")


def example_5_kill():
    """ray.kill ends an actor; its pending and later calls raise RayActorError."""
    s = Sleeper.remote()
    ray.get(s.nap.remote(0))
    pending = s.nap.remote(10)  # still running when the kill lands
    # ray.kill is asynchronous: it sends the kill and returns at once. A call made right
    # after it can still reach the actor before it dies and return normally, so we only
    # make the next call once we've seen the death through `pending`.
    ray.kill(s)
    for label, call in [
        ("call in flight during the kill", lambda: pending),
        ("call made after the death", lambda: s.nap.remote(0)),
    ]:
        try:
            ray.get(call())
        except ray.exceptions.RayActorError as e:
            print(f"  {label}: {type(e).__name__}")


# --------------------------------------------------------------------------- exercises


def ex_1_replay_buffer():
    """A ring-buffer actor: add(items), size(), sample(k, seed) with a fixed capacity."""
    @ray.remote
    class ReplayBuffer:
        def __init__(self, capacity):
            self.capacity = capacity
            self.store = []
            self.dequeue = deque(maxlen=capacity)
            self.buffer = np.empty(capacity, dtype=np.int64)
            self.buffer_count = 0

        def add(self, items):
            # append items, dropping the oldest beyond capacity
            for item in items:
                if len(self.store) < self.capacity:
                    self.store.append(item)
                else:
                    self.store = self.store[1:] + [item]
        
        def add_dequeue(self, items):
            self.dequeue.extend(items)

        def add_buffer(self, items):
            for item in items:
                self.buffer[self.buffer_count % self.capacity] = item
                self.buffer_count += 1

        def add_buffer_optimal(self, items):
            # With more items than capacity, only the last `capacity` survive; dropping the
            # rest first also avoids repeated slots in the fancy assignment below.
            skipped = max(0, len(items) - self.capacity)
            items = items[skipped:]
            self.buffer_count += skipped
            slots = (self.buffer_count + np.arange(len(items))) % self.capacity
            self.buffer[slots] = items
            self.buffer_count += len(items)

        def sample_buffer(self, k, seed):
            # Only the first min(count, capacity) slots hold data; the rest is np.empty garbage.
            filled = min(self.buffer_count, self.capacity)
            idx = np.random.default_rng(seed).choice(filled, k, replace=False)
            return self.buffer[idx].tolist()

        def size(self):
            return len(self.store)

        def sample(self, k, seed):
            # random.Random(seed).sample(<your storage as a list>, k)
            return random.Random(seed).sample(self.store, k)
        
        def sample_dequeue(self, k, seed):
            return random.Random(seed).sample(self.dequeue, k)

    buf = ReplayBuffer.remote(capacity=5)
    buf.add.remote([1, 2, 3])
    buf.add.remote([4, 5, 6, 7])
    check(ray.get(buf.size.remote()) == 5, "capacity not respected")
    sample = ray.get(buf.sample.remote(3, seed=0))
    check(len(sample) == 3 and set(sample) <= {3, 4, 5, 6, 7}, f"bad sample {sample}")
    for add in ("add_buffer", "add_buffer_optimal"):
        nbuf = ReplayBuffer.remote(capacity=5)
        getattr(nbuf, add).remote([1, 2, 3])
        getattr(nbuf, add).remote([4, 5, 6, 7])
        sample = ray.get(nbuf.sample_buffer.remote(5, seed=0))
        check(sorted(sample) == [3, 4, 5, 6, 7], f"{add}: buffer holds {sorted(sample)}")

    # Timing: overflow (capacity 20k, 40k items added) and sampling (1M items, 100 x 1024).
    big = ReplayBuffer.remote(capacity=20_000)
    for method in ("add", "add_dequeue", "add_buffer", "add_buffer_optimal"):
        with timer(f"{method}: 40k items into capacity 20k"):
            ray.get([getattr(big, method).remote(list(range(i, i + 1000))) for i in range(0, 40_000, 1000)])
    huge = ReplayBuffer.remote(capacity=1_000_000)
    # Lists of ints are pickled item by item, numpy arrays travel as one buffer. The gap
    # only shows with big batches; at 1000 items per call the call overhead dominates.
    for kind, make in (("list", lambda i: list(range(i, i + 100_000))), ("numpy array", lambda i: np.arange(i, i + 100_000))):
        batches = [make(i) for i in range(0, 1_000_000, 100_000)]
        with timer(f"add_buffer_optimal: 1M items as {kind}s of 100k"):
            ray.get([huge.add_buffer_optimal.remote(b) for b in batches])
    ray.get([m.remote(list(range(i, i + 10_000))) for i in range(0, 1_000_000, 10_000) for m in (huge.add, huge.add_dequeue, huge.add_buffer_optimal)])
    for method in ("sample", "sample_dequeue", "sample_buffer"):
        with timer(f"{method}: 100 x 1024 from 1M"):
            ray.get([getattr(huge, method).remote(1024, s) for s in range(100)])


def ex_2_actor_talks_to_actor():
    """A Producer actor, given a Sink's handle, pushes 10 items into it."""
    @ray.remote
    class Sink:
        def __init__(self):
            self.items = []

        def put(self, x):
            self.items.append(x)

        def all(self):
            return self.items

    @ray.remote
    class Producer:
        def __init__(self, sink):
            self.sink = sink

        def produce(self, n):
            # put 0..n-1 into the sink; make sure all puts landed before returning
            refs = [self.sink.put.remote(i) for i in range(n)]
            ray.get(refs)

    sink = Sink.remote()
    producer = Producer.remote(sink)
    ray.get(producer.produce.remote(10))
    check(ray.get(sink.all.remote()) == list(range(10)), "sink did not receive 0..9")


def ex_3_named_lookup_from_a_task():
    """A task finds a named actor by name (no handle passed) and records its result there."""
    @ray.remote
    class Results:
        def __init__(self):
            self.d = {}

        def record(self, k, v):
            self.d[k] = v

        def all(self):
            return self.d

    results = Results.options(name="results").remote()  # create Results registered under the name "results"

    @ray.remote
    def worker(i):
        handle = ray.get_actor("results")  # look up "results"
        ray.get(handle.record.remote(i, i * i))

    ray.get([worker.remote(i) for i in range(5)])
    check(ray.get(results.all.remote()) == {i: i * i for i in range(5)}, "wrong results")
    ray.kill(results)


def ex_4_pool_of_actors():
    """Spread 20 jobs round-robin over 4 Sleeper-like actors and finish in ~1 s, not ~4 s."""
    @ray.remote
    class Worker:
        def job(self, i):
            time.sleep(0.2)
            return i

    workers = [Worker.remote() for _ in range(4)]  # 4 actors
    ray.get([w.job.remote(-1) for w in workers])  # warm-up: actors started

    t0 = time.perf_counter()
    refs = [workers[i%4].job.remote(i) for i in range(20)]  # job i goes to workers[i % 4]
    out = ray.get(refs)
    elapsed = time.perf_counter() - t0

    check(out == list(range(20)), "wrong results")
    check(elapsed < 1.6, f"took {elapsed:.2f} s")


EXAMPLES = [
    example_1_state_lives_in_the_actor,
    example_2_handles_can_be_passed,
    example_3_named_actors,
    example_4_one_method_at_a_time,
    example_5_kill,
]
EXERCISES = [ex_1_replay_buffer, ex_2_actor_talks_to_actor, ex_3_named_lookup_from_a_task, ex_4_pool_of_actors]

if __name__ == "__main__":
    ray.init(num_cpus=8)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
