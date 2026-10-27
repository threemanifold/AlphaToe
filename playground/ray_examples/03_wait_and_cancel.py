"""Lesson 3: waiting for some results, timeouts, cancelling, streaming.

THE CONCEPT
-----------
`ray.get(refs)` waits for ALL of them. Often you want the first ones that finish:

    ready, not_ready = ray.wait(refs, num_returns=1, timeout=None)

returns two lists that partition `refs`: `ready` holds up to `num_returns` refs whose values
exist, `not_ready` the rest. With `timeout=0` it never blocks: a cheap "is it done yet?"
poll (this is how a driver checks that a long-running actor loop is still alive).

Related tools:
- `ray.get(ref, timeout=s)` raises `ray.exceptions.GetTimeoutError` if not ready in time.
- `ray.cancel(ref)` cancels a pending or running task; `ray.get` on it then raises
  `ray.exceptions.TaskCancelledError`. `force=True` kills the worker process.
- Bounded in-flight work (backpressure): keep at most K tasks outstanding, `ray.wait` for
  one, submit the next. Stops the driver from flooding the cluster or the object store.
- A remote *generator* (a task that `yield`s) streams values: `.remote()` returns an
  iterator of refs, each available as soon as it is yielded, before the task ends.
"""

import random
import time

import ray
from _common import check, run, timer

# --------------------------------------------------------------------------- examples


@ray.remote
def sleepy(seconds, label):
    time.sleep(seconds)
    return label


def example_1_as_completed():
    """Process results in the order they finish, not the order submitted."""
    refs = [sleepy.remote(s, f"{s:.1f}s") for s in (1.2, 0.3, 0.9, 0.6)]
    while refs:
        [done], refs = ray.wait(refs, num_returns=1)
        print("  finished:", ray.get(done))


def example_2_poll_with_timeout_zero():
    """ray.wait(timeout=0) never blocks: a liveness / progress check."""
    ref = sleepy.remote(1.0, "done")
    for _ in range(4):
        ready, _ = ray.wait([ref], timeout=0)
        print("  ready?", bool(ready))
        time.sleep(0.4)


def example_3_get_timeout():
    """ray.get with a timeout raises GetTimeoutError instead of blocking forever."""
    ref = sleepy.remote(3, "late")
    try:
        ray.get(ref, timeout=0.5)
    except ray.exceptions.GetTimeoutError:
        print("  timed out after 0.5 s; the task is still running")
    ray.cancel(ref)


def example_4_cancel():
    """Cancel a running task; ray.get then raises TaskCancelledError."""
    ref = sleepy.remote(10, "never")
    time.sleep(0.5)
    ray.cancel(ref)
    try:
        ray.get(ref)
    except ray.exceptions.TaskCancelledError:
        print("  task cancelled")


@ray.remote
def produce(n):
    for i in range(n):
        time.sleep(0.3)
        yield i * i


def example_5_streaming_generator():
    """A generator task: consume each yielded value as soon as it exists."""
    t0 = time.perf_counter()
    for ref in produce.remote(5):
        print(f"  t={time.perf_counter() - t0:.1f}s got {ray.get(ref)}")


# --------------------------------------------------------------------------- exercises


def ex_1_first_finisher_wins():
    """Run 6 randomized 'solvers'; keep the fastest answer and cancel the rest."""
    raise NotImplementedError

    @ray.remote
    def solver(seed):
        rng = random.Random(seed)
        time.sleep(rng.uniform(0.2, 3.0))
        return seed

    refs = [solver.remote(s) for s in range(6)]
    with timer("first finisher"):
        ready, others = ...  # wait for exactly one
        winner = ...
    ...  # cancel every other ref

    durations = {s: random.Random(s).uniform(0.2, 3.0) for s in range(6)}
    check(winner == min(durations, key=durations.get), f"{winner} was not the fastest")


def ex_2_bounded_in_flight():
    """Run 30 tasks while never having more than 4 outstanding at once."""
    raise NotImplementedError

    @ray.remote
    def work(i):
        time.sleep(0.05)
        return i

    max_in_flight = 4
    in_flight, results, peak = [], [], 0
    for i in range(30):
        if len(in_flight) >= max_in_flight:
            ...  # wait for one ref, move its value into `results`, shrink `in_flight`
        in_flight.append(work.remote(i))
        peak = max(peak, len(in_flight))
    results += ...  # drain whatever is left

    check(sorted(results) == list(range(30)), "missing results")
    check(peak <= max_in_flight, f"peak in-flight was {peak}")


def ex_3_deadline():
    """Collect whatever finished within 1 second, report the rest as unfinished."""
    raise NotImplementedError

    durations = [0.2, 0.5, 2.0, 0.8, 3.0, 0.1]
    refs = [sleepy.remote(d, d) for d in durations]

    # Hint: ray.wait with num_returns=len(refs) and a timeout returns early only when
    # everything is ready; otherwise it returns at the timeout with whatever is ready.
    ready, not_ready = ...
    finished = sorted(ray.get(ready))

    for r in not_ready:
        ray.cancel(r)
    check(finished == [0.1, 0.2, 0.5, 0.8], f"got {finished}")


def ex_4_streaming_running_mean():
    """Write a generator task that yields the running mean of a list, one value per element."""
    raise NotImplementedError

    @ray.remote
    def running_mean(xs):
        ...  # yield mean(xs[:1]), mean(xs[:2]), ...

    means = [ray.get(r) for r in running_mean.remote([2, 4, 6, 8])]
    check(means == [2, 3, 4, 5], f"got {means}")


EXAMPLES = [
    example_1_as_completed,
    example_2_poll_with_timeout_zero,
    example_3_get_timeout,
    example_4_cancel,
    example_5_streaming_generator,
]
EXERCISES = [ex_1_first_finisher_wins, ex_2_bounded_in_flight, ex_3_deadline, ex_4_streaming_running_mean]

if __name__ == "__main__":
    ray.init(num_cpus=8)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
