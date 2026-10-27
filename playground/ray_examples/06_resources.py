"""Lesson 6: resources, placement and placement groups.

THE CONCEPT
-----------
Ray schedules by *logical* resources, not by measuring load. Each node advertises a
dictionary such as {"CPU": 14, "GPU": 1, "memory": ...}; each task or actor declares what
it needs; Ray only starts it on a node with that much still free, and subtracts it while
it runs. Nothing stops a "1 CPU" task from using 8 threads: the numbers are bookkeeping.

    @ray.remote(num_cpus=2, num_gpus=0.5)       # defaults: tasks 1 CPU; actors 1 CPU to
    def f(): ...                                # schedule, 0 CPU while alive
    f.options(num_cpus=0.1).remote()             # override per call
    ray.init(num_cpus=4, num_gpus=2, resources={"selfplay": 8})   # declare the node

- Fractional GPUs (0.5, 0.25, ...) pack several actors onto one GPU, e.g. a learner and an
  inference server sharing a card. Inside an actor, `ray.get_gpu_ids()` (or
  `ray.get_runtime_context().get_accelerator_ids()["GPU"]`) tells which GPU(s) Ray gave
  it; on a CUDA machine Ray also sets CUDA_VISIBLE_DEVICES, so torch sees only those.
- Custom resources are arbitrary labels with counts: use them to pin roles to node types
  ("this node offers 'learner': 1") or as a concurrency limit.
- Work whose request can never be met is "infeasible" and stays pending forever (Ray
  logs a warning). Work whose request is merely busy waits its turn.
- *Placement groups* reserve a set of resource *bundles* atomically (all or nothing), with
  a strategy: PACK (same node if possible), SPREAD, STRICT_PACK, STRICT_SPREAD. Actors are
  then scheduled into a specific bundle. Use it for gangs that must start together, e.g.
  several learners for distributed data-parallel training.

This machine has no CUDA GPU, so `ray.init(num_gpus=2)` below declares two *logical* GPUs.
Scheduling works exactly as on a GPU box; only torch would not find a device.
"""

import os
import time

import ray
from _common import check, run, timer
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

# --------------------------------------------------------------------------- examples


def example_1_what_the_cluster_offers():
    """cluster_resources() is the total, available_resources() what is free right now."""
    total = ray.cluster_resources()
    print("  total:", {k: v for k, v in total.items() if k in ("CPU", "GPU", "selfplay")})

    @ray.remote(num_cpus=3)
    class Hog:
        def ping(self):
            return "ok"

    h = Hog.remote()
    ray.get(h.ping.remote())
    time.sleep(0.5)  # available_resources() is refreshed periodically, not instantly
    print("  with a 3-CPU actor alive, free CPU:", ray.available_resources().get("CPU"))
    ray.kill(h)


@ray.remote
class GpuUser:
    def gpus(self):
        return ray.get_gpu_ids(), os.environ.get("CUDA_VISIBLE_DEVICES")


def example_2_fractional_gpus():
    """Four actors at 0.5 GPU fill two logical GPUs, two per card."""
    actors = [GpuUser.options(num_gpus=0.5).remote() for _ in range(4)]
    for i, (ids, cvd) in enumerate(ray.get([a.gpus.remote() for a in actors])):
        print(f"  actor {i}: gpu ids {ids}  CUDA_VISIBLE_DEVICES={cvd}")
    print("  free GPU now:", ray.available_resources().get("GPU", 0.0))
    for a in actors:
        ray.kill(a)


@ray.remote
def nap(s):
    time.sleep(s)
    return s


def example_3_resources_as_a_concurrency_limit():
    """The custom resource decides how many run at once (num_cpus=0 takes CPUs out of it)."""
    ray.get([nap.options(num_cpus=0).remote(0) for _ in range(6)])  # warm up 6 workers
    with timer("6 naps of 0.3 s needing 1 'selfplay' unit each (8 declared: all at once)"):
        ray.get([nap.options(num_cpus=0, resources={"selfplay": 1}).remote(0.3) for _ in range(6)])
    with timer("6 naps of 0.3 s needing 4 'selfplay' units each (2 at a time)"):
        ray.get([nap.options(num_cpus=0, resources={"selfplay": 4}).remote(0.3) for _ in range(6)])


def example_4_infeasible():
    """Asking for more than any node has: the task never starts."""
    ref = nap.options(num_gpus=3).remote(0)
    ready, _ = ray.wait([ref], timeout=1.0)
    print("  started within 1 s?", bool(ready), "(look for the 'infeasible' warning above)")
    ray.cancel(ref)


def example_5_placement_group():
    """Reserve a learner bundle and a server bundle together, place actors into them."""
    pg = placement_group([{"CPU": 1, "GPU": 1}, {"CPU": 1, "GPU": 1}], strategy="PACK")
    ray.get(pg.ready())  # blocks until every bundle is reserved
    print("  reserved; free GPU outside the group:", ray.available_resources().get("GPU", 0.0))

    actors = [
        GpuUser.options(
            num_gpus=1,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=i
            ),
        ).remote()
        for i in range(2)
    ]
    print("  gpus per actor:", [ids for ids, _ in ray.get([a.gpus.remote() for a in actors])])
    for a in actors:
        ray.kill(a)
    remove_placement_group(pg)


# --------------------------------------------------------------------------- exercises


def ex_1_learner_and_server_share_a_gpu():
    """Put a learner and an inference server on the SAME GPU, each with half of it."""
    raise NotImplementedError

    @ray.remote
    class Role:
        def __init__(self, name):
            self.name = name

        def gpu(self):
            return ray.get_gpu_ids()

    # Occupy GPU 0 fully first, so the pair has to land together on the other card.
    blocker = Role.options(num_gpus=1).remote("blocker")
    ray.get(blocker.gpu.remote())

    learner = ...  # Role("learner") with half a GPU
    server = ...  # Role("server") with half a GPU
    lg, sg = ray.get([learner.gpu.remote(), server.gpu.remote()])

    check(lg == sg and len(lg) == 1, f"learner on {lg}, server on {sg}")
    for a in (blocker, learner, server):
        ray.kill(a)


def ex_2_cpu_hungry_tasks():
    """Declare a task as needing 2 CPUs, so at most 2 of them run on our 4-CPU cluster."""
    raise NotImplementedError

    @ray.remote  # <- change the decorator
    def heavy(i):
        time.sleep(0.3)
        return i

    t0 = time.perf_counter()
    ray.get([heavy.remote(i) for i in range(4)])
    elapsed = time.perf_counter() - t0
    check(elapsed > 0.55, f"expected two rounds (~0.6 s + worker start-up), took {elapsed:.2f} s")


def ex_3_pin_by_custom_resource():
    """Make 'actor' work only schedulable where a 'selfplay' resource exists, 1 unit each."""
    raise NotImplementedError

    @ray.remote
    class SelfPlay:
        def ping(self):
            return "ok"

    # 8 units of 'selfplay' are declared in ray.init below: 8 fit, the 9th must wait.
    # Also pass num_cpus=0: creating an actor briefly needs 1 CPU by default, and with
    # 4 CPUs that would make creation trickle in 4 at a time.
    actors = ...  # create 9 SelfPlay actors, each requiring 1 unit of "selfplay"
    refs = [a.ping.remote() for a in actors]
    ready, not_ready = ray.wait(refs, num_returns=9, timeout=3)

    check(len(ready) == 8 and len(not_ready) == 1, f"{len(ready)} started, expected 8")
    for a in actors:
        ray.kill(a)


def ex_4_gang_of_learners():
    """Reserve 2 bundles {CPU: 1, GPU: 1} as one placement group and start a learner in each."""
    raise NotImplementedError

    @ray.remote
    class Learner:
        def __init__(self, rank):
            self.rank = rank

        def info(self):
            return self.rank, ray.get_gpu_ids()

    pg = ...  # 2 bundles, strategy "PACK"
    ...  # wait for the group to be ready
    learners = ...  # Learner(rank) for rank 0, 1, each in bundle `rank`, asking for 1 GPU

    infos = ray.get([l.info.remote() for l in learners])
    check(sorted(r for r, _ in infos) == [0, 1], "ranks missing")
    check(len({tuple(g) for _, g in infos}) == 2, f"learners should get distinct GPUs: {infos}")
    for l in learners:
        ray.kill(l)
    remove_placement_group(pg)


EXAMPLES = [
    example_1_what_the_cluster_offers,
    example_2_fractional_gpus,
    example_3_resources_as_a_concurrency_limit,
    example_4_infeasible,
    example_5_placement_group,
]
EXERCISES = [
    ex_1_learner_and_server_share_a_gpu,
    ex_2_cpu_hungry_tasks,
    ex_3_pin_by_custom_resource,
    ex_4_gang_of_learners,
]

if __name__ == "__main__":
    ray.init(num_cpus=4, num_gpus=2, resources={"selfplay": 8})
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
