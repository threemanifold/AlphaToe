"""Lesson 1: remote functions (tasks).

THE CONCEPT
-----------
`ray.init()` starts a small Ray cluster on this machine: a scheduler, an object store and a
pool of idle worker processes (one per CPU by default). Your script is the *driver*.

Decorating a function with `@ray.remote` turns it into a *task*. Calling `f.remote(args)`
does NOT run it in your process: it sends it to a worker and immediately returns an
`ObjectRef`, a ticket for a result that will exist later. `ray.get(ref)` blocks until the
value is ready and returns it. `ray.get([r1, r2, ...])` does the same for a list.

    @ray.remote
    def f(x): ...

    ref = f.remote(3)      # returns at once; work starts on some worker
    value = ray.get(ref)   # blocks for the result

Mental rules:
- Submit everything first, `ray.get` once at the end. `ray.get` inside a loop that also
  submits makes the work sequential again.
- Tasks are stateless: each call may run in a different worker process. Globals you mutate
  in a task are not visible to the driver or to other tasks.
- Arguments and return values are serialized (pickled), so they must be picklable.
- A task can itself launch tasks (nested parallelism).
"""

from itertools import count
import os
import time

import ray
from _common import check, run, timer

# --------------------------------------------------------------------------- examples


@ray.remote
def square(x):
    return x * x


@ray.remote
def slow_square(x):
    time.sleep(0.5)
    return x * x


@ray.remote
def whoami(i):
    return i, os.getpid()


def example_1_hello_task():
    """A task returns an ObjectRef; ray.get turns it into a value."""
    ref = square.remote(4)
    print("  what .remote() returned:", ref)
    print("  ray.get(ref):", ray.get(ref))


def example_2_parallelism():
    """Eight 0.5 s tasks: sequential vs parallel, and the get-in-a-loop anti-pattern."""
    with timer("submit all, then get all (parallel)"):
        refs = [slow_square.remote(i) for i in range(8)]
        print("  ", ray.get(refs))

    with timer("get right after each submit (accidentally sequential)"):
        values = [ray.get(slow_square.remote(i)) for i in range(8)]
        print("  ", values)


def example_3_tasks_run_in_other_processes():
    """Tasks run in worker processes, not in the driver."""
    print("  driver pid:", os.getpid())
    for i, pid in ray.get([whoami.remote(i) for i in range(6)]):
        print(f"  task {i} ran in pid {pid}")


COUNTER = 0


@ray.remote
def bump_global():
    global COUNTER
    COUNTER += 1
    return COUNTER


def example_4_no_shared_state():
    """Mutating a global inside a task does not touch the driver's global."""
    print("  tasks saw:", ray.get([bump_global.remote() for _ in range(5)]))
    print("  driver's COUNTER is still:", COUNTER)
    print("  (state belongs in an actor, lesson 4)")


@ray.remote
def sum_of_squares(n):
    # A task launching tasks. ray.get inside a task is fine: Ray lends the blocked
    # worker's CPU back to the pool while it waits.
    return sum(ray.get([square.remote(i) for i in range(n)]))


def example_5_nested_tasks():
    """A task can submit tasks of its own."""
    print("  sum of squares 0..9 =", ray.get(sum_of_squares.remote(10)))


# --------------------------------------------------------------------------- exercises
# Delete the `raise NotImplementedError` line and replace each `...`.


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n**0.5) + 1):
        if n % d == 0:
            return False
    return True


def ex_1_count_primes():
    """Count primes below 200_000 by splitting the range into 8 chunks run as tasks."""
    @ray.remote
    def count_primes_in(lo, hi):
        # return how many n in [lo, hi) are prime (use is_prime)
        prime_count = 0
        for i in range(lo, hi):
            if is_prime(i):
                prime_count +=1
        return prime_count

    limit, chunks = 200_000, 8
    step = limit // chunks
    refs = [count_primes_in.remote(step*i, step*(i+1)) for i in range(8)]
    total = sum(ray.get(refs))

    check(total == 17984, f"expected 17984 primes, got {total}")


def ex_2_remote_from_plain_function():
    """Make a remote version of an existing plain function without redefining it."""

    def add(a, b):
        return a + b

    # Hint: `ray.remote` is an ordinary function too; it does not have to be a decorator.
    remote_add = ray.remote(add)
    result = ray.get(remote_add.remote(2, 3))

    check(result == 5, f"expected 5, got {result}")


def ex_3_multiple_returns():
    """A task that returns two separate ObjectRefs (min and max of a list)."""

    # Hint: @ray.remote(num_returns=2) makes `.remote()` return a tuple of refs,
    # one per element of the returned tuple.
    # define a remote function `min_max(xs)` here, returning (min, max)
    @ray.remote(num_returns=2)
    def min_max(xs) : return min(xs), max(xs)

    lo_ref, hi_ref = min_max.remote([5, 3, 9, 1, 7])
    check(isinstance(lo_ref, ray.ObjectRef), "expected separate ObjectRefs")
    check(ray.get([lo_ref, hi_ref]) == [1, 9], "wrong min / max")


def ex_4_beat_the_clock():
    """Run 12 calls of a 2 s task on 4 CPUs in one round (~2 s), not three (~6 s)."""

    @ray.remote
    def two_seconds(i):
        time.sleep(2)
        return i

    t0 = time.perf_counter()
    # Each task asks for 1 CPU by default; ray.init(num_cpus=4) below leaves only 4 slots,
    # so 12 tasks take 3 rounds. Sleeping does not need a CPU: ask for less with
    # two_seconds.options(num_cpus=...).remote(i). (Expect ~1 s extra: Ray has to start
    # 8 more worker processes the first time.)
    results = ray.get([two_seconds.options(num_cpus=0.25).remote(i) for i in range(12)])
    elapsed = time.perf_counter() - t0

    check(sorted(results) == list(range(12)), "missing results")
    check(elapsed < 4.5, f"took {elapsed:.2f} s")


EXAMPLES = [
    example_1_hello_task,
    example_2_parallelism,
    example_3_tasks_run_in_other_processes,
    example_4_no_shared_state,
    example_5_nested_tasks,
]
EXERCISES = [ex_1_count_primes, ex_2_remote_from_plain_function, ex_3_multiple_returns, ex_4_beat_the_clock]

if __name__ == "__main__":
    # num_cpus caps how many 1-CPU tasks run at once. Without it Ray uses all your cores.
    ray.init(num_cpus=4)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
