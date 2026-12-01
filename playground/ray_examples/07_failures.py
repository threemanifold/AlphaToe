"""Lesson 7: errors, retries and dead actors.

THE CONCEPT
-----------
Two very different kinds of failure:

1. Application errors: your code raises. The exception is stored as the task's result and
   re-raised when someone calls `ray.get` on it (with the remote traceback attached). The
   raised object is a `RayTaskError` that is ALSO an instance of the original class, so
   `except ValueError:` works. Errors propagate through dependencies: if `a` fails, a task
   taking `a` as argument fails with the same error without running.

2. System failures: the worker process or its node dies (segfault, OOM kill, os._exit,
   machine lost).
   - Tasks are retried automatically: `max_retries` (default 3) for system failures.
     `retry_exceptions=True` (or a list of exception classes) also retries app errors.
     Retries mean tasks should be idempotent.
   - Actors are NOT restarted by default. A dead actor makes pending and future calls raise
     `ray.exceptions.RayActorError` (`ActorDiedError`). `max_restarts=N` restarts it by
     re-running `__init__`: in-memory state is LOST, so persist what matters.
     `max_task_retries=M` re-submits calls that were in flight when it died.

Practical pattern for long-running role actors: a `run()` method that loops until told to
stop. The driver keeps the ref of `run()` and polls `ray.wait([run_ref], timeout=0)`:
ready means the loop ended, and `ray.get` on it tells you whether it returned or crashed.

Expect noisy "(raylet) A worker died..." log lines when running this file: that is Ray
reporting the crashes the examples cause on purpose.
"""

import os
import time

import ray
from _common import check, run

# --------------------------------------------------------------------------- examples


@ray.remote
def divide(a, b):
    return a / b


@ray.remote
def plus_one(x):
    return x + 1


def example_1_exceptions_propagate():
    """A remote exception is re-raised by ray.get, catchable as its original type."""
    try:
        ray.get(divide.remote(1, 0))
    except ZeroDivisionError as e:
        print("  caught as ZeroDivisionError; real type:", type(e).__name__)

    # The failure flows downstream: plus_one never runs.
    try:
        ray.get(plus_one.remote(divide.remote(1, 0)))
    except ZeroDivisionError:
        print("  a dependent task raises the upstream error too")


@ray.remote
class Attempts:
    def __init__(self):
        self.n = 0

    def next(self):
        self.n += 1
        return self.n


@ray.remote(max_retries=3)
def crashes_twice(attempts):
    n = ray.get(attempts.next.remote())
    if n <= 2:
        os._exit(1)  # simulate the worker process dying (a system failure)
    return f"succeeded on attempt {n}"


def example_2_system_failures_are_retried():
    """A task whose worker dies is retried automatically (max_retries)."""
    print("  ", ray.get(crashes_twice.remote(Attempts.remote())))


@ray.remote(max_restarts=2)
class Fragile:
    def __init__(self):
        self.calls = 0
        print("(Fragile.__init__ ran)")

    def call(self):
        self.calls += 1
        return self.calls

    def die(self):
        os._exit(1)


def example_3_actor_restart_loses_state():
    """max_restarts brings an actor back, with fresh state from __init__."""
    a = Fragile.remote()
    print("  calls before crash:", ray.get([a.call.remote() for _ in range(3)]))
    try:
        ray.get(a.die.remote())
    except ray.exceptions.RayActorError:
        print("  the call that crashed it raises RayActorError")
    time.sleep(1)  # restart takes a moment
    print("  after restart, counter starts over:", ray.get(a.call.remote()))


@ray.remote
class Loop:
    def __init__(self):
        self.stop = False

    def run(self, crash_after=None):
        i = 0
        while True:
            time.sleep(0.1)
            i += 1
            if crash_after is not None and i == crash_after:
                raise RuntimeError(f"boom at step {i}")
            if i == 10:
                return i


def example_4_liveness_of_a_run_loop():
    """Driver pattern: keep the ref of run(), poll it with timeout=0, inspect the outcome."""
    loops = {"healthy": Loop.remote(), "crashing": Loop.remote()}
    refs = {"healthy": loops["healthy"].run.remote(), "crashing": loops["crashing"].run.remote(3)}
    pending = dict(refs)
    while pending:
        for name, ref in list(pending.items()):
            if ray.wait([ref], timeout=0)[0]:
                try:
                    print(f"  {name}: returned {ray.get(ref)}")
                except Exception as e:  # noqa: BLE001
                    print(f"  {name}: failed with {type(e).__name__}: {str(e).splitlines()[-1]}")
                del pending[name]
        time.sleep(0.05)


# --------------------------------------------------------------------------- exercises


def ex_1_retry_application_errors():
    """A flaky task raising ConnectionError twice should succeed by being retried."""
    raise NotImplementedError

    @ray.remote  # <- configure retries so ConnectionError (an app error) is retried
    def flaky(attempts):
        n = ray.get(attempts.next.remote())
        if n <= 2:
            raise ConnectionError(f"attempt {n} failed")
        return n

    check(ray.get(flaky.remote(Attempts.remote())) == 3, "should succeed on attempt 3")


def ex_2_fallback_per_item():
    """Compute 1/x for each x; failed items become None instead of failing everything."""
    raise NotImplementedError

    xs = [1, 2, 0, 4, 0]
    refs = [divide.remote(1, x) for x in xs]
    out = []
    for r in refs:
        ...  # append the value, or None if this particular task raised ZeroDivisionError

    check(out == [1.0, 0.5, None, 0.25, None], f"got {out}")


def ex_3_actor_that_survives_and_remembers():
    """An actor that restarts after a crash AND keeps its count (persist to a file)."""
    raise NotImplementedError

    path = "/tmp/ray_course_counter.txt"
    if os.path.exists(path):
        os.remove(path)

    @ray.remote  # <- allow one restart
    class Durable:
        def __init__(self, path):
            self.path = path
            self.n = ...  # read the saved count from self.path if it exists, else 0

        def incr(self):
            self.n += 1
            ...  # save self.n to self.path
            return self.n

        def die(self):
            os._exit(1)

    d = Durable.remote(path)
    ray.get([d.incr.remote() for _ in range(3)])
    try:
        ray.get(d.die.remote())
    except ray.exceptions.RayActorError:
        pass
    time.sleep(1)
    check(ray.get(d.incr.remote()) == 4, "state was lost across the restart")


def ex_4_supervisor():
    """Restart a role whose run() loop crashed, until it completes once successfully."""
    raise NotImplementedError

    @ray.remote
    class Worker:
        def run(self, attempts):
            n = ray.get(attempts.next.remote())
            time.sleep(0.1)
            if n < 3:
                raise RuntimeError(f"crash #{n}")
            return f"done on start #{n}"

    attempts = Attempts.remote()
    restarts = 0
    worker = Worker.remote()
    run_ref = worker.run.remote(attempts)
    while True:
        ready, _ = ray.wait([run_ref], timeout=0.05)
        if not ready:
            continue
        try:
            result = ...  # the loop finished: get its result
            break
        except RuntimeError:
            ...  # kill the old worker, start a new one, re-launch run(attempts), count it

    check(result == "done on start #3" and restarts == 2, f"{result}, {restarts} restarts")


EXAMPLES = [
    example_1_exceptions_propagate,
    example_2_system_failures_are_retried,
    example_3_actor_restart_loses_state,
    example_4_liveness_of_a_run_loop,
]
EXERCISES = [
    ex_1_retry_application_errors,
    ex_2_fallback_per_item,
    ex_3_actor_that_survives_and_remembers,
    ex_4_supervisor,
]

if __name__ == "__main__":
    ray.init(num_cpus=4)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
