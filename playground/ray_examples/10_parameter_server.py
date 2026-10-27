"""Advanced 1: a parameter server (lessons 2, 3, 4 together).

THE PATTERN
-----------
One actor holds the model weights (the *parameter server*). Several worker actors each hold
a shard of the data and compute gradients for whatever weights they are given. The driver
orchestrates. The model is plain linear regression in numpy, so the Ray structure is all
there is to look at.

    sync:  every step, all workers compute a gradient on the same weights; the server
           averages them and updates. Simple, deterministic, as slow as the slowest worker.
    async: each worker's gradient is applied as soon as it arrives (ray.wait), and that
           worker immediately continues from the newest weights. No waiting for stragglers,
           but gradients are computed on slightly stale weights.

Things to notice in the code:
- `ps.apply.remote(*grad_refs)` passes refs as top-level args: the server receives arrays,
  and Ray starts `apply` only when all gradients exist. The driver never touches gradients.
- `weights_ref = ps.get_weights.remote()` is passed straight to every worker: no ray.get
  in the driver loop, so the driver is never the bottleneck.
- The async loop is the bounded-in-flight pattern from lesson 3, keyed by worker.
"""

import time

import numpy as np
import ray
from _common import check, run

DIM, N_PER_WORKER, LR = 50, 2_000, 0.1


def make_shard(seed, true_w):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N_PER_WORKER, DIM))
    y = X @ true_w + 0.01 * rng.standard_normal(N_PER_WORKER)
    return X, y


@ray.remote
class ParameterServer:
    def __init__(self, dim, lr):
        self.w = np.zeros(dim)
        self.lr = lr
        self.updates = 0

    def apply(self, *grads):
        self.w -= self.lr * np.mean(grads, axis=0)
        self.updates += 1
        return self.w

    def get_weights(self):
        return self.w

    def num_updates(self):
        return self.updates


@ray.remote
class DataWorker:
    def __init__(self, seed, true_w, delay=0.0):
        self.X, self.y = make_shard(seed, true_w)
        self.delay = delay  # simulate a slower machine

    def gradient(self, w):
        time.sleep(self.delay)
        residual = self.X @ w - self.y
        return self.X.T @ residual / len(self.y)

    def loss(self, w):
        return float(np.mean((self.X @ w - self.y) ** 2))


def setup(n_workers, delays=None):
    true_w = np.random.default_rng(123).standard_normal(DIM)
    delays = delays or [0.0] * n_workers
    ps = ParameterServer.remote(DIM, LR)
    workers = [DataWorker.remote(i, true_w, delays[i]) for i in range(n_workers)]
    ray.get([wk.loss.remote(np.zeros(DIM)) for wk in workers])  # all actors up before timing
    return ps, workers


def mean_loss(workers, w):
    return float(np.mean(ray.get([wk.loss.remote(w) for wk in workers])))


# --------------------------------------------------------------------------- examples


def example_1_synchronous():
    """Synchronous data-parallel SGD: all workers, one averaged step."""
    ps, workers = setup(4, delays=[0.01, 0.01, 0.01, 0.05])
    t0 = time.perf_counter()
    weights = ps.get_weights.remote()
    for step in range(60):
        grads = [wk.gradient.remote(weights) for wk in workers]
        weights = ps.apply.remote(*grads)  # a ref; the next step's workers depend on it
        if step % 20 == 0:
            print(f"  step {step:3d}  loss {mean_loss(workers, weights):.4f}")
    w = ray.get(weights)
    print(f"  final loss {mean_loss(workers, w):.5f} in {time.perf_counter() - t0:.2f} s "
          f"(paced by the 0.05 s straggler)")


def example_2_asynchronous():
    """Asynchronous SGD: apply each gradient on arrival, no waiting for the straggler."""
    ps, workers = setup(4, delays=[0.01, 0.01, 0.01, 0.05])
    t0 = time.perf_counter()
    weights = ps.get_weights.remote()
    in_flight = {wk.gradient.remote(weights): wk for wk in workers}
    per_worker = {i: 0 for i in range(len(workers))}
    for _ in range(240):  # same number of gradients as the sync example (60 x 4)
        [grad_ref], _ = ray.wait(list(in_flight), num_returns=1)
        wk = in_flight.pop(grad_ref)
        per_worker[workers.index(wk)] += 1
        weights = ps.apply.remote(grad_ref)
        in_flight[wk.gradient.remote(weights)] = wk
    w = ray.get(weights)
    print(f"  final loss {mean_loss(workers, w):.5f} in {time.perf_counter() - t0:.2f} s")
    print(f"  gradients per worker: {per_worker} (the slow one contributes less)")
    print(f"  server applied {ray.get(ps.num_updates.remote())} updates")


# --------------------------------------------------------------------------- extensions


def ex_1_workers_pull_weights_themselves():
    """Pull model: workers fetch weights from the server and push gradients themselves."""
    raise NotImplementedError

    @ray.remote
    class PullWorker:
        def __init__(self, seed, true_w, ps):
            self.X, self.y = make_shard(seed, true_w)
            self.ps = ps

        def train(self, steps):
            for _ in range(steps):
                w = ...  # current weights from the server
                grad = self.X.T @ (self.X @ w - self.y) / len(self.y)
                ...  # push `grad` to the server and wait for it to be applied
            return steps

    true_w = np.random.default_rng(123).standard_normal(DIM)
    ps = ParameterServer.remote(DIM, LR)
    workers = [PullWorker.remote(i, true_w, ps) for i in range(4)]
    ray.get([wk.train.remote(50) for wk in workers])

    w = ray.get(ps.get_weights.remote())
    check(np.linalg.norm(w - true_w) < 0.05, f"did not converge: |w - w*| = {np.linalg.norm(w - true_w):.3f}")
    check(ray.get(ps.num_updates.remote()) == 200, "expected 4 x 50 updates")


def ex_2_sync_with_backup_workers():
    """Sync SGD that averages the first 3 of 4 gradients each step and drops the straggler's."""
    raise NotImplementedError

    ps, workers = setup(4, delays=[0.01, 0.01, 0.01, 0.2])
    t0 = time.perf_counter()
    weights = ps.get_weights.remote()
    for _ in range(60):
        grads = [wk.gradient.remote(weights) for wk in workers]
        fastest, _late = ...  # the first 3 that finish; the late one is simply ignored
        weights = ...  # apply the 3 fastest
    elapsed = time.perf_counter() - t0
    w = ray.get(weights)

    # Evaluate on the fast workers only: the straggler still has a queue of gradient calls
    # to work through (a plain actor runs them one by one), and its results are never used.
    check(mean_loss(workers[:3], w) < 0.01, "did not converge")
    check(elapsed < 3.0, f"{elapsed:.2f} s: still waiting for the straggler?")


EXAMPLES = [example_1_synchronous, example_2_asynchronous]
EXERCISES = [ex_1_workers_pull_weights_themselves, ex_2_sync_with_backup_workers]

if __name__ == "__main__":
    ray.init(num_cpus=8)
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
