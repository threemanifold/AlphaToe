# Ray runtime: the plan

Branch `ray-runtime`, started 2026-10-25 from `main` (which now holds the whole async
architecture, see `async_architecture.md` and the measurement log `transport_upgrade.md`).

Goal: run the async AlphaZero system on a Ray cluster, first on one machine (laptop, Modal
container, RunPod pod), then across nodes through SkyPilot. The current multiprocessing
runtime is kept; Ray is a second runtime beside it. Concepts are in `ray_primer.md`.

## Principles

- **One program, one image.** The driver stays a Python script. It creates Ray actors instead
  of processes; Ray places them on nodes by declared resources; every node runs the same code
  from the same environment. No services, no per-role images.
- **Roles do not change.** The self-play actor loop, the server loop, the replay service loop,
  the learner loop and the arena are functions that take their endpoints, queues and events as
  arguments (`run_actor_process`, `run_server_process`, `run_replay_process`,
  `run_learner_process`, `run_arena_process`). They keep running verbatim inside Ray actors.
  What changes is the runtime glue (`_Runtime` in `async_loop.py`) plus Ray-backed versions of
  the primitives the roles are handed.
- **Those primitives are the whole migration.** The cross-process surface of the roles is:

  | link | today | on Ray |
  |---|---|---|
  | actor <-> server requests | transport (`queue` / `socket` / `slots`) | Ray queue transport, reusing the `queue` endpoints |
  | actor -> replay (finished games) | `mp.Queue` | Ray queue |
  | every role -> driver (snapshots, ready, cycle) | `mp.Queue` | Ray queue |
  | driver -> roles (stop, stop_actors, stop_learners, finish, stop_replay) | `mp.Event` | flags actor, cached reads (poll <= 0.1 s) |
  | store version board (version, per-server loaded) | `ctx.Value` / `ctx.Array` | board actor, cached version reads |
  | learner <-> replay (sample / published / state) | `mp.Pipe` + `connection.wait` | channel interface: two Ray queues + wait-any |
  | learners among themselves | torch process group (gloo / nccl), rendezvous `tcp://127.0.0.1:port` | same, rendezvous on rank 0's node IP |
  | weights | files in `out_dir/params` | same; the directory must be visible to every node |

- **Ray primitives only, no custom networking.** Optimisation of any link is a later, separate
  discussion, driven by the step 7 measurement.
- **Placement by resources.** A learner asks for a GPU or a fraction, a server likewise, a
  self-play actor for one CPU. Ray sets the GPU mask inside each actor process, replacing the
  `CUDA_VISIBLE_DEVICES` juggling of `_spawn`; fractional GPUs give the learner + server
  colocation used on RunPod.
- **Expect it to be slow at first.** Each queue put / get is a remote call of about a
  millisecond, against 3 ms server rounds on small nets. The Ray path will lose to the `queue`
  transport on the laptop by a clear factor; we measure and record it. For language-model-sized
  rounds (seconds) the overhead vanishes, and that is the case being built for.

## Preserve the current code (no fork)

The multiprocessing runtime stays as is: it is the reference the sync bit-for-bit test runs
on, the fast single-machine path, and the Modal path. The Ray runtime is a sibling module with
the same surface, so the driver loop in `train_async` is shared and a config field picks the
runtime. Two shared pieces need a behaviour-preserving refactor first, both covered by the
existing suite:

- the learner <-> replay pipe: the replay loop selects over its learners with
  `multiprocessing.connection.wait` and `PrefetchSampler` blocks on `conn.poll`; these are the
  only two places a role calls multiprocessing directly. They get a small channel interface
  (send, recv, poll, wait-any) whose first implementation is the pipe it replaces;
- the parameter store's shared memory (version counter, per-server loaded slots) moves behind
  a board object the store delegates to; the multiprocessing board is today's shared values.

Price: two runtimes (two small files) to maintain until Ray is proven.

## Steps

One commit per step; each ends with the suite green and, from step 4, a small Ray-path run on
the laptop. Measurements go to `transport_upgrade.md` as before. Cloud spend only on explicit
approval of box and duration.

| # | step | status |
|---|---|---|
| 1 | **Install and baseline.** Ray as an optional extra. A scratch script measures on the laptop: actor call round trip, queue put / get, object-store transfer of one request batch. Numbers recorded as the reference for later results. | done 2026-10-26: `uv sync --extra ray` (Ray 2.59.0); `analysis/async_az/ray_bench.py`, findings in its docstring and in `transport_upgrade.md`. Two things the next steps must carry: set `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` before `import ray` (Ray's uv-run worker hook breaks on this laptop; the workers then hang), and the Ray queue's ceiling of ~1k requests/s on one shared queue |
| 2 | **Seams in the multiprocessing path, no behaviour change.** Channel interface for learner <-> replay; board behind the store; runtime-selection seam in `train_async`. Acceptance: the sync bit-for-bit test and the full suite. | in progress, one commit per seam: A done 2026-10-26 (`async_az/channel.py`; a learner leaves by a close marker, and a send to a learner that left is `Closed`, not an error); B done 2026-10-27 (`Board` / `MPBoard` in `async_az/params.py`, the store delegates; `ParameterStore(root, ctx)` unchanged for callers, `board=` for Ray); C done 2026-10-27 (`AsyncConfig.runtime`, default `"mp"`, and `make_runtime` in `async_loop.py`: context, store, truncate on resume, `_Runtime`; its docstring lists the surface a sibling runtime mirrors). Step done |
| 3 | **The Ray primitives** (new module): queue wrapper (maps Ray's `Empty` to `queue.Empty`), flags actor + cached events, board actor, two-queue channel with wait-any, Ray queue transport reusing `QueueActorEndpoint` / `QueueServerEndpoint`. Unit tests beside the transport and store tests. | done 2026-10-29: `async_az/ray_primitives.py` (`RayQueue`, `RayFlags` / `RayEvent`, `RayBoard`, `RayChannel` + `ray_channel_pair`, `RayQueueTransport`), tests in `tests/test_ray_primitives.py` (one Ray session per run, skipped without the extra); cached flag and version reads refresh every 0.1 s; `wait_any` polls the learners' queues every 1 ms; the unchanged replay loop runs as a Ray task over Ray channels |
| 4 | **The Ray runtime.** A generic role actor running one of the existing entry functions; a runtime class mirroring `_Runtime` (same start order: learners, ready via the reports queue, replay, servers, actors, arena; liveness via the run references; close = events, bounded wait, kill). First end-to-end run: tiny tictactoe on the laptop. A few async tests parameterised over both runtimes. | done 2026-10-29: `async_az/ray_runtime.py` (`Role` actor, `_Live` run references, `RayRuntime` mirroring `_Runtime`, `make_ray_runtime` owning the Ray session unless one exists); `make_runtime` gained the `"ray"` branch; the driver loads the final weights before `close()`. Training and resume tests run on both runtimes (shared `ray_session` fixture in `tests/conftest.py`). First comparison in `transport_upgrade.md`: 5.4k states/s on Ray vs 19k on mp, the queue ceiling |
| 5 | **Stop, resume, arena on Ray.** The signal handler only sets events, so mostly verification: the SIGTERM test, the resume test and the arena driver test on the Ray runtime. | done 2026-10-29: SIGTERM and arena driver tests run on both runtimes (resume since step 4); the arena role asks for its workers' CPUs. Checked by hand on Ray: SIGINT to the whole process group finishes gracefully with the checkpoint, and a SIGKILLed driver takes its local Ray session with it (no processes left). Found and fixed: Ray reads `RAY_ENABLE_UV_RUN_RUNTIME_ENV` once at import, so it is set at the top of `tests/conftest.py`, and `make_ray_runtime` refuses to start with the hook on instead of hanging |
| 6 | **Several learners on Ray.** Rendezvous address from the rank-0 learner actor (node IP + free port). The elastic-resume test on Ray with two gloo learners. | done 2026-10-30: `Role.rendezvous()` picks a free port on the rank-0 learner's own node (`ray.util.get_node_ip_address`); the runtime creates the learner actors first, asks rank 0, then starts the runs. DDP lockstep and elastic resume tests run on both runtimes (two gloo learners on Ray, ~20 s each). On the laptop Ray reports the node as 127.0.0.1, so the address only differs on a cluster |
| 7 | **Measure and write up.** Laptop comparison of the two runtimes at the same configuration: states/s, server idle, learner idle, per link. Input to the optimisation discussion (the existing `socket` transport is address-based and cross-node already: one candidate with no new transport code). | done 2026-10-30: `analysis/async_az/runtime_compare.py`, write-up in `transport_upgrade.md`. Small net: 5.4k states/s on Ray vs 80k on mp (15x), 680 requests/s, the server 90 % in queue operations; large net (othello6 resnet): 2.7k vs 4.9k (1.8x), server 49 % in queue operations. Only the request path costs; the other links are invisible. Link decision deferred to after step 9, candidates in order: `socket` transport unchanged, direct actor calls, one queue per server |
| 8 | **Single-box cloud parity.** Launcher gains `--runtime ray`. Same RunPod task YAML, Ray local on the pod, resume on the volume. First cloud spend of the plan. | part 1 done 2026-10-30 (Modal instead of RunPod, CPU container): `--runtime` in the launcher, `ray` extra in the Modal images, `ray.init` told the container quota + small object store, CPU-slot check; fresh + resume runs clean, see `transport_upgrade.md`. Part 2 done 2026-10-30, Modal T4:2 (learner cuda:0, server cuda:1, 8 actors): fresh + resume clean, ~$0.30. Link-bound: server 89 % in queue ops, actors wait 90 %, 1.8k states/s against 22.7k for the socket run on the same box class; the queue's per-call cost is ~4x the laptop's on Modal. Recommendation: take the link decision before step 9 |
| 9 | **Multi-node.** SkyPilot task with `num_nodes: 2`: the run section starts the Ray head and workers from the node rank variables, the driver runs on the head; learners and servers land on the GPU node, actors on the CPU node, by resource requests (GPU node offers few CPUs to Ray, or actors request a custom resource). Open item to settle first: shared storage for `out_dir` (params, checkpoint, arena) visible to all nodes: SkyPilot bucket mount or the provider's shared filesystem; depends on the cloud (Nebius first, per the earlier comparison). | part 1 done 2026-10-30 on GCP (user's choice, two spot T4 nodes): `--stateful-node` pinning, `RAY_ADDRESS` cluster connect, `infra/sky/gcp_two_t4.yaml`; actors on node 1, everything stateful on node 0, 15-17k states/s over the slots transport across nodes (server io 70 µs/request). No shared storage needed for this layout. Part 2 done 2026-10-31: four CPU nodes, run directory on a GCS bucket (`MOUNT_CACHED`), servers pinned to worker nodes (`--server-node`); two fixes on the way (bounded ingest drain 294a450, not-yet-visible weights file skipped 99036a5); 50k states/s, 20 versions, everything on the bucket. Measured costs: ~5 s bucket delay per version (servers 43 % of the time one version behind), replay 98 % in per-record ingest gets (learner starved). Next lever: batch gets on the ingest queue or ingest over sockets |

## Link decision (2026-10-30, after step 8)

Implemented 2026-10-30 (`Role.address`, `make_transport(..., addresses)`, the Ray runtime builds the transport from `cfg.transport`): on the laptop Ray with `slots` equals mp on the large net (5.3k states/s both, server io 3 %) and reaches 68 % of mp on the small net (76k vs 112k; the rest is the learner <-> replay Ray channel against a 0.6 ms step), see `transport_upgrade.md`. Confirmed on Modal T4:2 the same day (`ray_gpu_2`): 22.3k states/s against 1.8k with the Ray queue, server io per request 76 µs against 3.9 ms, the T4 server now the bottleneck (73 % eval); on par with the October 24 mp socket run per actor.

Decided: the request path (actors <-> servers) leaves Ray. The Ray runtime honours
`transport` like the mp runtime: `socket` / `slots` become per-pair TCP connections at
`host:port` addresses on the servers' nodes (the existing transport, unchanged; Ray places the
roles and hands out the addresses), `queue` stays as the Ray-queue fallback the tests keep
exercising. Reason: the Ray queue costs 2-4 remote calls per request at 0.5 ms (laptop) to
2 ms (Modal sandbox) each, through one queue actor; a T4 round of this net is 4.4 ms, so the
GPU box ran link-bound (step 8). Noted for later, not dropped: **direct actor calls**, the
server as a Ray actor whose inference method the actors call (one remote call per request,
6-9k requests/s per server in the step 1 bench, no sockets to plumb across nodes); it changes
the server role into an asynchronous batching actor and keeps Ray's per-call cost on every
request, so it is the candidate to revisit if the per-pair connections become a burden at
scale (connections = actors x servers) or when the server role is reworked anyway.

## Out of scope (separate decisions after step 7)

- turning roles into actor classes with methods (the loops stay loops);
- Ray Train for the learners (our `Strategy` runs torch distributed inside the role actors);
- moving weights through the object store or NCCL broadcast instead of files;
- any custom transport on the Ray path.

## Agreed, still open from before

- replay-ratio budget offset on resume (counters are cumulative; user deferred);
- staggered game-slot starts (actor cohorts finish in waves after a restart);
- `--report-every` launcher flag (5 s snapshots too coarse for 3 s GPU cycles);
- `ckpt_every` must suit the box's version cadence.
