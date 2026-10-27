"""Lesson 2: objects, the object store and ObjectRefs as arguments.

THE CONCEPT
-----------
Every task result lives in Ray's *object store*, a shared-memory area per node. An ObjectRef
is a pointer into it. You can also put values there yourself:

    ref = ray.put(big_array)      # store once, get a ref

Passing refs around is the key to performance:
- Pass a ref as a *top-level argument* to a task and Ray resolves it for you: the task
  receives the value, and it waits until the value exists. That lets you chain tasks
  `g.remote(f.remote(x))` without the driver ever calling ray.get in between. Ray builds the
  dependency graph and runs things as soon as their inputs are ready.
- Refs *nested* inside a list/dict/object are NOT resolved: the task receives the refs and
  must ray.get them itself. Useful when the task should decide what to fetch.
- Passing a large value directly (`f.remote(big_array)`) serializes it into the store on
  every call. `ray.put` it once and pass the ref many times.
- numpy arrays in the store are read zero-copy by every process on the node. The array you
  get back is READ-ONLY (it is a view onto shared memory). Copy it if you need to mutate.
- Objects are reference-counted: once no ref to an object exists anywhere, it is freed.
"""

import time

import numpy as np
import ray
from _common import check, run, timer

# --------------------------------------------------------------------------- examples


@ray.remote
def total(arr):
    return float(arr.sum())


def example_1_put_once():
    """Passing a 200 MB array by value 10 times vs ray.put once and passing the ref."""
    big = np.ones(25_000_000)  # 200 MB of float64
    with timer("by value, 10 tasks (serialize 10x)"):
        ray.get([total.remote(big) for _ in range(10)])
    with timer("ray.put once, pass the ref 10x"):
        ref = ray.put(big)
        ray.get([total.remote(ref) for _ in range(10)])


@ray.remote
def load(n):
    time.sleep(0.3)
    return list(range(n))


@ray.remote
def double(xs):
    return [2 * x for x in xs]


@ray.remote
def add_up(xs, ys):
    return sum(xs) + sum(ys)


def example_2_chaining():
    """Refs as arguments: build a small DAG, ray.get only at the end."""
    data = load.remote(10)  # ref
    doubled = double.remote(data)  # receives the *list*; Ray waits for `data` first
    result = add_up.remote(data, doubled)  # two dependencies
    print("  the driver holds only refs:", result)
    print("  final value:", ray.get(result))


@ray.remote
def what_did_i_get(top_level, nested):
    return type(top_level).__name__, type(nested[0]).__name__


def example_3_top_level_vs_nested():
    """Top-level refs are resolved for the task, refs inside containers are not."""
    r = ray.put(42)
    top, nested = ray.get(what_did_i_get.remote(r, [r]))
    print(f"  top-level arg arrived as: {top}")
    print(f"  ref inside a list arrived as: {nested}")


@ray.remote
def try_to_mutate(arr):
    try:
        arr[0] = 99
        return "mutated in place"
    except ValueError as e:
        return f"ValueError: {e}"


def example_4_zero_copy_is_read_only():
    """numpy values from the store are read-only views onto shared memory."""
    ref = ray.put(np.zeros(5))
    print("  in a task:", ray.get(try_to_mutate.remote(ref)))
    arr = ray.get(ref)
    print("  in the driver, arr.flags.writeable =", arr.flags.writeable)
    print("  arr.copy() is writeable:", arr.copy().flags.writeable)


@ray.remote
def make_payload():
    return np.arange(5)


@ray.remote
def make_ref():
    # Returning a ref from a task gives the caller a ref to a ref.
    return make_payload.remote()


def example_5_refs_to_refs():
    """A task may return refs; then ray.get gives you a ref, not a value."""
    outer = ray.get(make_ref.remote())
    print("  first get:", outer)
    print("  second get:", ray.get(outer))


# --------------------------------------------------------------------------- exercises


def ex_1_shared_weights():
    """Score 16 candidate vectors against one big shared matrix, storing the matrix once."""
    raise NotImplementedError

    rng = np.random.default_rng(0)
    W = rng.standard_normal((2000, 2000))  # 32 MB, imagine these are network weights
    candidates = [rng.standard_normal(2000) for _ in range(16)]

    @ray.remote
    def score(weights, v):
        return float(np.linalg.norm(weights @ v))

    w_ref = ...  # put W in the object store once
    scores = ...  # one task per candidate, every task uses w_ref

    expected = [float(np.linalg.norm(W @ v)) for v in candidates]
    check(np.allclose(scores, expected), "scores differ from the local computation")


def ex_2_diamond_dag():
    """Build the diamond  a -> (b, c) -> d  using only refs; one ray.get at the end."""
    raise NotImplementedError

    @ray.remote
    def source():
        return 10

    @ray.remote
    def plus_one(x):
        return x + 1

    @ray.remote
    def times_two(x):
        return x * 2

    @ray.remote
    def combine(x, y):
        return x * y

    a = ...  # source
    b = ...  # plus_one(a)
    c = ...  # times_two(a)
    d = ...  # combine(b, c)

    check(isinstance(b, ray.ObjectRef) and isinstance(d, ray.ObjectRef), "use refs only")
    check(ray.get(d) == 11 * 20, f"expected 220, got {ray.get(d)}")


def ex_3_task_resolves_nested_refs():
    """A task that receives a list of refs and fetches them itself."""
    raise NotImplementedError

    parts = [ray.put(np.full(3, i)) for i in range(5)]

    @ray.remote
    def concat(list_of_refs):
        # `list_of_refs` is a list of ObjectRefs here (nested, so not resolved for you).
        ...

    out = ray.get(concat.remote(parts))
    check(out.tolist() == [i for i in range(5) for _ in range(3)], f"got {out}")


def ex_4_mutate_safely():
    """Normalize a shared array inside a task without hitting the read-only error."""
    raise NotImplementedError

    @ray.remote
    def normalize(arr):
        ...  # return arr scaled to sum 1; the input is read-only

    ref = ray.put(np.array([1.0, 1.0, 2.0]))
    out = ray.get(normalize.remote(ref))
    check(np.allclose(out, [0.25, 0.25, 0.5]), f"got {out}")
    check(ray.get(ref).tolist() == [1.0, 1.0, 2.0], "the original must not change")


EXAMPLES = [
    example_1_put_once,
    example_2_chaining,
    example_3_top_level_vs_nested,
    example_4_zero_copy_is_read_only,
    example_5_refs_to_refs,
]
EXERCISES = [ex_1_shared_weights, ex_2_diamond_dag, ex_3_task_resolves_nested_refs, ex_4_mutate_safely]

if __name__ == "__main__":
    ray.init(num_cpus=4)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
