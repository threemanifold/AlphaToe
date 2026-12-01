"""Lesson 8: coordination between long-running actors (queues, flags, boards).

THE CONCEPT
-----------
Lessons 1-7 were request/response: someone calls, someone answers. Long-running systems
(self-play actors, a replay service, a learner) instead run loops that exchange data
continuously. Ray has no special primitives for that; you build them from actors:

- `ray.util.queue.Queue(maxsize=...)`: a FIFO queue living in a small actor. Any process
  holding it can `put` / `get` (with `block` and `timeout`), raising
  `ray.util.queue.Empty` / `Full`. Use `put_nowait_batch` / `get_nowait_batch` to move many
  items in one remote call: each call is a round trip (~0.1-1 ms), so batching matters.
- A *flags* actor replaces `multiprocessing.Event`: `set(name)`, `is_set(name)`. Loops poll
  it, ideally not on every iteration (cache the answer for ~0.1 s).
- A *board* actor holds small shared facts (current weights version, who loaded what).
  Large data stays in the object store; the board stores ObjectRefs to it.

Storing refs in an actor: wrap them in a list/dict when passing them in (`[ref]`), else
Ray resolves a top-level ref into its value (lesson 2). An actor holding a ref keeps the
object alive; replacing the ref lets the old object be freed.

Shutdown recipe: set a stop flag, wait for the run() refs with a timeout, then ray.kill
anything still alive.
"""

import time

import numpy as np
import ray
from _common import check, run, timer
from ray.util.queue import Empty, Queue

# --------------------------------------------------------------------------- examples


@ray.remote
def producer(q, worker_id, n):
    for i in range(n):
        q.put((worker_id, i))
    return n


def example_1_queue_between_processes():
    """Tasks put into a Ray Queue, the driver drains it."""
    q = Queue(maxsize=100)
    ray.get([producer.remote(q, w, 5) for w in range(3)])
    items = []
    while True:
        try:
            items.append(q.get(timeout=0.2))
        except Empty:
            break
    print(f"  got {len(items)} items, first few: {items[:4]}")
    q.shutdown()


def example_2_batching_queue_calls():
    """1000 single puts vs one put_nowait_batch: count the round trips."""
    q = Queue()
    with timer("1000 x put"):
        for i in range(1000):
            q.put(i)
    with timer("1 x put_nowait_batch(1000 items)"):
        q.put_nowait_batch(list(range(1000)))
    with timer("1 x get_nowait_batch(2000)"):
        print("  drained:", len(q.get_nowait_batch(2000)))
    q.shutdown()


@ray.remote
class Flags:
    def __init__(self):
        self.flags = set()

    def set(self, name):
        self.flags.add(name)

    def is_set(self, name):
        return name in self.flags


@ray.remote
class Looper:
    def run(self, flags):
        steps, last_check, stop = 0, 0.0, False
        while not stop:
            steps += 1
            time.sleep(0.01)  # one unit of "work"
            if time.monotonic() - last_check > 0.1:  # cached read of the flag
                stop = ray.get(flags.is_set.remote("stop"))
                last_check = time.monotonic()
        return steps


def example_3_stop_flag():
    """Loops poll a flags actor every 0.1 s; the driver sets 'stop' to end them."""
    flags = Flags.remote()
    loopers = [Looper.remote() for _ in range(3)]
    runs = [lp.run.remote(flags) for lp in loopers]
    time.sleep(0.5)
    flags.set.remote("stop")
    done, alive = ray.wait(runs, num_returns=len(runs), timeout=2)
    print(f"  stopped: {len(done)}, still alive: {len(alive)}, steps: {ray.get(done)}")
    for a in alive:
        ray.cancel(a)


@ray.remote
class Board:
    def __init__(self):
        self.version, self.ref = 0, None

    def publish(self, version, boxed_ref):
        self.version, self.ref = version, boxed_ref[0]

    def version_now(self):
        return self.version

    def latest(self):
        return self.version, [self.ref]  # boxed, so the caller receives the ref itself


def example_4_board_with_refs():
    """A board stores the current version and a ref to the weights in the object store."""
    board = Board.remote()
    for v in (1, 2):
        weights = np.full(4, float(v))
        ray.get(board.publish.remote(v, [ray.put(weights)]))
    version, [ref] = ray.get(board.latest.remote())
    print(f"  version {version}, ref {ref}, value {ray.get(ref)}")


# --------------------------------------------------------------------------- exercises


def ex_1_pipeline_with_sentinels():
    """3 producers -> queue -> 1 consumer task; each producer ends with a None sentinel."""
    raise NotImplementedError

    @ray.remote
    def produce(q, wid, n):
        for i in range(n):
            q.put(wid * 100 + i)
        ...  # signal "this producer is done"

    @ray.remote
    def consume(q, n_producers):
        total, done = 0, 0
        while done < n_producers:
            item = ...  # blocking get
            ...  # count sentinels, add up everything else
        return total

    q = Queue(maxsize=10)  # small: producers block when the consumer falls behind
    consumer = consume.remote(q, 3)
    ray.get([produce.remote(q, w, 20) for w in range(3)])
    expected = sum(w * 100 + i for w in range(3) for i in range(20))
    check(ray.get(consumer) == expected, "wrong total")


def ex_2_stop_actors_then_learner():
    """Two flags: 'stop_actors' ends the actor loops first, then 'stop_learner'."""
    raise NotImplementedError

    @ray.remote
    class Role:
        def run(self, flags, my_flag):
            steps = 0
            while not ...:  # poll `my_flag` on the flags actor (every 0.05 s is fine)
                steps += 1
                time.sleep(0.05)
            return steps

    flags = Flags.remote()
    actor_runs = [Role.remote().run.remote(flags, "stop_actors") for _ in range(2)]
    learner_run = Role.remote().run.remote(flags, "stop_learner")
    time.sleep(0.3)

    ...  # set "stop_actors" and wait (with a timeout) for actor_runs to finish
    check(not ray.wait([learner_run], timeout=0.2)[0], "the learner stopped too early")
    ...  # set "stop_learner" and wait for it
    check(ray.wait([learner_run], timeout=2)[0] != [], "the learner did not stop")


def ex_3_pull_weights_only_when_changed():
    """A worker polls the board's version and fetches weights only when it changed."""
    raise NotImplementedError

    @ray.remote
    class Worker:
        def __init__(self, board):
            self.board, self.version, self.weights, self.fetches = board, -1, None, 0

        def maybe_refresh(self):
            v = ray.get(self.board.version_now.remote())  # cheap call
            if v != self.version:
                ...  # call board.latest, unbox the ref, ray.get the weights, count a fetch
            return self.version, float(self.weights.sum()), self.fetches

    board = Board.remote()
    ray.get(board.publish.remote(1, [ray.put(np.ones(10))]))
    w = Worker.remote(board)
    for _ in range(3):
        ray.get(w.maybe_refresh.remote())
    ray.get(board.publish.remote(2, [ray.put(np.full(10, 2.0))]))
    version, total, fetches = ray.get(w.maybe_refresh.remote())

    check((version, total, fetches) == (2, 20.0, 2), f"got {(version, total, fetches)}")


def ex_4_batched_transfer():
    """Move 5000 items through a queue using at most 20 remote queue calls in total."""
    raise NotImplementedError

    @ray.remote
    def send(q, n, chunk):
        ...  # put 0..n-1 in chunks of `chunk` items per call

    q = Queue()
    ray.get(send.remote(q, 5000, 500))  # 10 calls
    received = []
    while len(received) < 5000:
        received += ...  # get up to 1000 at a time without blocking (careful: it raises
        #                  Empty if you ask for more than are present; check q.size())
    check(received == list(range(5000)), "items missing or out of order")
    q.shutdown()


EXAMPLES = [
    example_1_queue_between_processes,
    example_2_batching_queue_calls,
    example_3_stop_flag,
    example_4_board_with_refs,
]
EXERCISES = [
    ex_1_pipeline_with_sentinels,
    ex_2_stop_actors_then_learner,
    ex_3_pull_weights_only_when_changed,
    ex_4_batched_transfer,
]

if __name__ == "__main__":
    ray.init(num_cpus=8)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
