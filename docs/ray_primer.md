# Ray, the parts we will use

A reminder, not a tutorial: the concepts behind `ray_plan.md`, in the order they matter to
us, with the mental model first and the API second. Version in mind: Ray 2.x.

## 1. The mental model

**One program across machines.** A Ray cluster is a set of nodes running Ray's daemons. One
ordinary Python process, the *driver*, connects to it and asks for work to be run elsewhere.
The driver is our `train_async`. Nobody else on the cluster runs "the program"; everyone else
runs pieces the driver hands out. This is what makes Ray the opposite of microservices: there
is a single control flow, in one script, and the cluster is its execution substrate.

**Same code everywhere, roles decided at runtime.** Every node has the package importable
(SkyPilot syncs the workdir; or `runtime_env={"working_dir": ...}` on `ray.init` ships it).
Each node runs a pool of idle worker processes. A node becomes "a server node" only because
the driver created an actor there and told it to run the server loop. Our Python never asks
which machine it is on.

**Three daemons.**
- *GCS* (global control store), on the head node: the cluster's registry (nodes, actors,
  resources, named actors). Workers register with it at `ray start --address=<head>:6379`.
- *raylet*, one per node: local scheduler and worker-pool manager; owns that node's slice of
  the object store.
- *object store* (plasma), one per node, in shared memory (`/dev/shm`): where results and
  large arguments live; zero-copy for numpy within a node, copied over the network between
  nodes on demand.

Plus a dashboard on the head (port 8265) and `ray status` from any node.

## 2. Tasks, actors, object refs

```python
import ray
ray.init()                      # local cluster on this machine (head + workers); or
ray.init(address="auto")        # connect to a cluster started with `ray start`

@ray.remote
def square(x):                  # a task: stateless, runs once somewhere, returns a ref
    return x * x

@ray.remote
class Counter:                  # an actor: a stateful object living in one worker process
    def __init__(self): self.n = 0
    def incr(self): self.n += 1; return self.n

ref = square.remote(3)          # ObjectRef at once; the work runs elsewhere
c = Counter.remote()            # actor handle; constructor runs in the worker
r = c.incr.remote()             # method call -> ObjectRef
ray.get([ref, r])               # [9, 1]: block for the values
```

Rules that shape our design:
- A **task** is a function call placed anywhere; an **actor** is an object pinned to one
  worker process for its lifetime. Our roles are actors because they hold state (a model, a
  buffer, G games) and run long loops.
- Every `.remote()` returns immediately with an `ObjectRef`; `ray.get` blocks for the value,
  `ray.wait(refs, num_returns=1, timeout=...)` waits for some of them. A long-running method
  (our `run`) gives a ref that completes when the loop returns; `ray.wait` on it with
  `timeout=0` is our liveness check, and a dead actor turns the ref into a `RayActorError`.
- By default an actor executes **one method call at a time**, in order, on one thread. A
  method that loops forever therefore blocks all other calls to that actor. That is why our
  role actor's `run` is the only thing we ever call on it, and why control (stop, version)
  flows through separate small actors rather than methods on the roles. (Threaded actors:
  `max_concurrency=n`; async actors: `async def` methods. Not needed yet.)
- Arguments and return values go through the object store. Small ones are inlined into the
  RPC; large ones are put in the store and the ref travels. A numpy array read from the store
  is a zero-copy, **read-only** view. `ray.put(x)` stores explicitly and gives a ref to pass
  around many times.
- Functions and classes are pickled **by reference** when they live in an importable module
  (our case), by value (cloudpickle) when defined in `__main__` or a notebook. By reference is
  what we want: the worker imports `async_az.inference` and runs the same code.

## 3. Resources and placement

```python
Role.options(num_cpus=1).remote()                 # a self-play actor
Role.options(num_gpus=1).remote()                 # a learner on a whole GPU
Role.options(num_gpus=0.5).remote()               # learner and server sharing one GPU
Role.options(resources={"cpu_node": 1}).remote()  # custom resource, set at `ray start`
```

- Resources are **declarations for the scheduler**, not enforcement. `num_cpus=1` reserves
  one unit of the node's CPU count; Ray does not pin threads or cgroups. The exception is
  GPUs: Ray sets `CUDA_VISIBLE_DEVICES` in the actor's process to the GPU(s) it was given, so
  the actor sees only those (as `cuda:0`). Fractions share the same physical GPU; nothing
  stops two sharers from each filling the memory, that is on us.
- What a node offers is set at start: `ray start --num-cpus=4 --num-gpus=1
  --resources='{"cpu_node": 8}'`; defaults are the node's detected cores (cgroup-aware in
  containers) and GPUs. Telling the GPU node it has few CPUs is how we keep self-play actors
  off it.
- The scheduler picks any node with the resources free. To **colocate** a set of actors (DDP
  learners on one node, or learner + server on one GPU) use a placement group:

  ```python
  from ray.util.placement_group import placement_group
  from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
  pg = placement_group([{"GPU": 1, "CPU": 2}] * 2, strategy="STRICT_PACK")   # 2 bundles, one node
  ray.get(pg.ready())
  Role.options(num_gpus=1, scheduling_strategy=PlacementGroupSchedulingStrategy(
      placement_group=pg, placement_group_bundle_index=0)).remote()
  ```
  `PACK` / `SPREAD` are preferences, `STRICT_*` are requirements. Bundles reserve resources
  atomically (all or nothing), which is what a torch process group needs.
- Node identity when we do need it (DDP rendezvous): inside the actor,
  `ray.util.get_node_ip_address()` and a free port; the driver passes `tcp://ip:port` to the
  other ranks. `ray.get_gpu_ids()` says which GPU(s) the actor holds.

## 4. Lifetime and failure

- An actor lives while a handle to it exists and the driver is alive; when the driver exits,
  everything it created is torn down. `ray.kill(actor)` kills it at once (no cleanup);
  returning from its last method and dropping the handle ends it gracefully. Our `close`:
  set the stop flags, `ray.wait` on the run refs with a bound, `ray.kill` the rest.
- `lifetime="detached"` plus `name="..."` makes an actor outlive the driver and findable by
  `ray.get_actor(name)` (the service-discovery-like lookup). Useful later for a store or a
  registry that several drivers share; not for a training run's roles.
- `max_restarts=n` restarts a crashed actor with a fresh `__init__` (state lost unless the
  actor rebuilds it, e.g. a server reloading weights from the store); `max_task_retries` for
  tasks. We start with zero restarts and treat a dead role as a run failure, as today.
- The object store is bounded (default about 30% of RAM, and `/dev/shm` size in containers);
  objects nobody references are freed; when full, Ray spills to disk and slows down. Our
  payloads are small, but a queue nobody drains is a leak here as everywhere.

## 5. Ray's queue (what our links become first)

`ray.util.queue.Queue(maxsize=0)` is an actor holding a Python queue; `put(item, block,
timeout)` and `get(block, timeout)` mirror `queue.Queue`, each one a method call on that
actor (so about a millisecond per operation and a serialisation of the item). Its `Empty` /
`Full` are Ray's own classes, not `queue.Empty`, hence the thin wrapper in step 3. It is the
simplest correct cross-node channel and the slowest; fine for ingest, reports and learner
batches, and the measured cost on the actor <-> server link is what step 7 is for.

Events do not exist in Ray. The idiom is a tiny actor holding flags, read by a method call.
Hot loops must not call it every iteration; our wrapper caches the value and refreshes it at
most every tenth of a second, so a stop lands within that.

## 6. Clusters

```bash
# head
ray start --head --port=6379 --dashboard-host=0.0.0.0
# every worker node
ray start --address=<head_ip>:6379
# driver, on the head
python -m scripts.train_async --runtime ray ...      # ray.init(address="auto") inside
```

- All nodes must reach each other on Ray's ports (GCS 6379, dashboard 8265, raylet and
  worker port ranges): one private network, no NAT. VMs in one VPC, Kubernetes pods, RunPod
  instant clusters qualify; standalone RunPod pods do not.
- SkyPilot runs its own internal Ray on port 6380 for provisioning; ours on 6379 is separate.
  In a `num_nodes: N` task the run section sees `SKYPILOT_NODE_RANK`, `SKYPILOT_NODE_IPS`
  (one per line, head first) and `SKYPILOT_NUM_NODES`; rank 0 starts the head and the driver,
  the others start a worker and block until the job ends. That shell is the only rank
  branch in the whole system.
- On Kubernetes the same thing is KubeRay: a `RayCluster` resource whose head gets a Service,
  workers join it, and a `RayJob` runs the driver. Same driver, same actors.
- Debugging: `ray status` (resources, pending demands), `ray list actors`, the dashboard,
  and `/tmp/ray/session_latest/logs/` on each node. Actor stdout / stderr is forwarded to
  the driver's terminal prefixed with the actor's pid and IP, which is how our per-cycle
  prints keep working.

## 7. The rest of Ray (for orientation only)

Ray AIR libraries sit on top of the core above: **Ray Train** (torch distributed inside
placement groups, with checkpointing; what our `Strategy` does by hand), **Ray Data**
(datasets as pipelines of tasks), **Ray Serve** (HTTP model serving with autoscaling), **Ray
Tune** (hyperparameter search), **RLlib** (RL algorithms as actor hierarchies). The RL
post-training frameworks for language models (veRL, OpenRLHF, SkyRL, NeMo-RL) use Ray core
and placement groups the way we plan to, with vLLM engines as the inference actors and
FSDP learners in a group, and they are the reference for the weight-sync problem when models
get large.

## 8. Vocabulary

| word | meaning here |
|---|---|
| driver | the process that calls `ray.init` and creates everything: our `train_async` |
| head / worker node | the node running GCS; every other node |
| worker (process) | an idle Python process in a node's pool, becomes a task's or actor's host |
| task | a stateless remote function call |
| actor | a stateful remote object pinned to one worker process |
| ObjectRef | a future for a value in the object store |
| object store | per-node shared-memory store for arguments and results |
| resource | a scheduling unit (CPU, GPU, custom label) declared per node and requested per actor |
| placement group | an atomic reservation of resource bundles, used to colocate or spread actors |
| runtime env | per-job or per-actor environment (working dir, pip packages, env vars) shipped by Ray |
| named / detached actor | an actor findable by name, optionally outliving the driver |
