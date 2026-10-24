# Async AlphaZero architecture

Reference design for the GPU-accelerated, asynchronous version of the training system.
Agreed 2026-10-18. The game is deliberately unspecified; the eventual models are 3B–7B
LLMs, so the design is inference-bound by construction.

## Principles

1. **Async by default, sync as a mode.** Game generation and training never wait for each
   other. The off-policiness this creates is a measured, bounded quantity (version lag). A
   synchronous *phasing* of the same components (play N games, then train, then publish) is a
   supported mode that must reproduce the existing serial loop (`training/loop.py`) exactly.
   That parity is the correctness test.
2. **Three resource pools.** Many CPU cores for search, a set of GPUs for inference, a set of
   GPUs for training. Each pool scales independently.
3. **Batching is the design.** A GPU needs hundreds of states per forward pass. Every
   interface is shaped so that batches form without anyone waiting on anyone else.
4. **Nothing precludes multi-GPU.** The trainer is one module (sampler in, versioned weights
   out) so data-parallel training drops in. An inference server is a service behind a handle;
   what is behind it (one GPU, a tensor-parallel group, a node, a vLLM instance) is its own
   business.
5. **Transport is a layer.** Shared memory on one machine, sockets across machines, same
   protocol.

## Flow

```mermaid
flowchart LR
    subgraph CPU["CPU pool"]
        A1["Actor 1<br/>G games, coroutine per game"]
        A2["Actor 2"]
        An["Actor N"]
    end
    subgraph INF["Inference pool (GPUs)"]
        S1["Inference server 1<br/>coalesce → forward → scatter"]
        Sk["Inference server k"]
    end
    subgraph TRN["Training pool (GPUs)"]
        T["Trainer<br/>sampler in, weights out"]
    end
    RB[("Replay buffer<br/>sliding window, versions")]
    PS[("Parameter store<br/>versioned weights")]
    C["Controller<br/>replay ratio, lag bound"]
    E["Evaluator<br/>arena / head-to-head"]

    A1 -- "leaf batches (tagged)" --> S1
    A2 -- "leaf batches" --> S1
    An -- "leaf batches" --> Sk
    S1 -- "priors, values, version<br/>→ per-actor inbox" --> A1
    S1 --> A2
    Sk --> An
    A1 -- "finished games<br/>(one unit, version-stamped)" --> RB
    A2 --> RB
    An --> RB
    RB -- "minibatches at replay ratio" --> T
    T -- "publish v+1" --> PS
    PS -- "fetch at own pace<br/>or push on publish" --> S1
    PS --> Sk
    PS --> E
    E -- "uses same servers" --> Sk
    C -. "pause / resume" .-> A1
    C -. "pause / resume" .-> T
    RB -. "arrival rate, lag" .-> C
```

ASCII version of the same picture:

```
   CPU pool                      Inference pool (GPUs)          Training pool (GPUs)
 ┌──────────────┐  leaf batches ┌──────────────────────┐        ┌──────────────────┐
 │ Actor 1      │──────────────▶│ Inference server 1   │        │ Trainer          │
 │  G games     │◀──────────────│  coalesce/forward/   │        │  sampler → w_v   │
 │  coroutines  │  inbox        │  scatter             │        └───────┬──────────┘
 ├──────────────┤               ├──────────────────────┤  publish v+1   │
 │ Actor 2 … N  │◀─────────────▶│ Inference server k   │◀───────────────┤
 └──────┬───────┘               └──────────▲───────────┘   ┌────────────▼─────────┐
        │ finished games                   │ fetch/push    │ Parameter store      │
        ▼ (version-stamped)                └───────────────│  versioned weights   │
 ┌──────────────┐  minibatches @ replay ratio              └────────────┬─────────┘
 │ Replay buffer│──────────────────────────────────────────▶ Trainer    │
 │ window, lag  │                                                       ▼
 └──────┬───────┘                                            ┌──────────────────┐
        │ arrival rate, lag                                  │ Evaluator        │
        ▼                                                    │ arena / h2h      │
 ┌──────────────┐  pause/resume actors or trainer            └──────────────────┘
 │ Controller   │
 └──────────────┘
```

Step by step:

1. Each actor advances each of its G games to the next leaf that needs the network, collects
   the G states into one batch, tags it, and sends it. It never waits for another actor.
2. An inference server coalesces batches from several actors up to `max_batch` or `max_wait`,
   runs the forward pass, splits the results by actor id into per-actor **inboxes**. It never
   waits for an actor.
3. The actor drains its inbox when its scheduling loop comes round, matches results to games
   by request id, and resumes the searches. Each position is stamped with the weight version
   that produced its search.
4. A finished game is written to the replay buffer as **one unit** (all positions, outcome,
   versions). Half-written games never exist.
5. The trainer samples from the buffer at the replay ratio and publishes versioned weights to
   the parameter store at a chosen cadence.
6. Inference servers and the evaluator pick up new versions, by polling at their own pace or
   by push on publish (including mid-decode swap for LLM servers; see "Weight pickup").
7. The controller keeps the generation/training invariant (see "Knobs and invariants").

## Components

| # | Component | Owns | Never does |
|---|-----------|------|------------|
| 1 | **Actor** (one per core) | G concurrent games as coroutines; local batch formation; version stamping; writing finished games | wait on another actor; hold network weights |
| 2 | **Inference server** (one per GPU / TP group / node) | coalescing, forward pass, scatter to inboxes; weight swap | wait on an actor; know what a game or tree is |
| 3 | **Replay buffer** (own process) | sliding window of games; insert / sample / evict; per-position version; lag statistics; compact storage + symmetry augmentation at sampling time (as `training/buffer.py`); serves ready-to-train minibatches to each learner over that learner's own pipe | train; decide the replay ratio |
| 4 | **Learner** (one process per rank, `async_az/learner.py`) | optimiser state, gradient steps, emitting `(version, weights)`; the parallel strategy (`async_az/parallel.py`: how the ranks share one model, who publishes, who holds a replay pipe, each rank's share of the global batch, the collective stop; `Single`, `DDP`) | talk to actors; sample without the controller's budget; live inside the driver |
| 5 | **Parameter store** (a directory + shared version counter, not a process) | canonical versioned weights, version inside the file; publish; pull at batch boundaries, later push (notify, GPU-to-GPU) | block the trainer |
| 6 | **Controller** (pure bookkeeping, lives inside the replay process) | the budget: samples consumed = replay ratio × positions generated, enforced by granting minibatches only when owed, in rounds across learners; the brake: generation pauses when the trainer is `max_owed_batches` behind; the generation bound (`max_version_lag`) is checked by the servers against the store | touch data; run as a process |
| 7 | **Evaluator** | arena vs fixed opponents, head-to-head between versions with opening diversity; one game per worker (latency matters here) | run its own network; it uses the inference servers |
| 8 | **Transport** | request/response framing, actor tags, bounded inboxes (backpressure); shared memory ↔ sockets | leak into any other component's logic |
| 9 | **Metrics & checkpointing** | every process keeps one `Stats` (timed sections, counters, states) and emits cumulative snapshots on a timer (`async_az/stats.py`); the probe (`async_az/probe.py`) differences them over any window into one fixed report: per kind the time budget in seconds and shares, rates, batch fill, lag statistics, realized ratio, bottleneck; used by the driver per publish cycle, by the benchmarks, and post hoc on a saved log; the checkpoint directory (`model/` by the strategy, `run.json` + `buffer.pt` by the publisher) | — |
| 10 | **Game & search core** | `Game` API and MCTS with a coroutine interface (yield leaf request, resume with result) | depend on anything above; this is what moves to a compiled language or a vectorised GPU game |

## Protocol between actor and inference server

```
request  = { actor_id, request_id, n, states[n, ...] , masks[n, A] }
response = { actor_id, request_id, priors[n, A], values[n], version_start, version_end }
```

- `actor_id` routes the response to the right inbox; `request_id` resumes the right game.
- `version_start == version_end` for single-forward-pass evaluation. They differ only when a
  leaf evaluation is a multi-token generation that spanned a hot weight swap; lag accounting
  uses both.
- Inboxes are bounded: an actor cannot have more requests in flight than inbox slots, which is
  the backpressure mechanism.
- First implementation (2026-10-18, `async_az/transport.py`): plain queues, in-process and
  `multiprocessing`, messages pickled. Chosen for simplicity and generality (variable-length
  requests later). Shared memory (actor-owned slot regions, small descriptors, zero copy
  on the host side) is a later optimisation behind the same interface, to be measured
  against the queue version. Multi-node: the same message over a socket.
- Transport upgrade (2026-10-24, log in `docs/transport_upgrade.md`): uint8 observations
  on the wire (step 1), one connection per (actor, server) pair over Unix or TCP sockets with
  the server multiplexing by `connection.wait` (step 2, `SocketTransport`), and the slot
  layout as the wire format (step 3, `SlotTransport`): a `Payload` spec built from the game's
  shapes says where every byte of a request (header, n obs rows, n mask rows) and of a
  response (header, priors, values) lives; the actor packs into one of its K slots and sends
  the used prefix with `send_bytes`, the server receives with `recv_bytes_into` into a
  preallocated staging region and hands out views valid until its next `take`; no pickling
  or allocation on the hot path, and both ends check the payload signature in the handshake.
  The endpoint interface is a `Protocol` (`post`/`drain`/`wait`, `take`/`reply`), so the
  carriers are interchangeable by name (`transport="queue" | "socket" | "slots"`). The same
  layout is the memory layout of the shared-memory carrier (step 4, colocated only: the
  server reads the actor's region and only the header crosses the connection), and the
  carrier can be chosen per (actor, server) pair, which is what makes colocated and
  disaggregated topologies an address list rather than a design fork.
- GPU server staging (2026-10-24, transport step 5): on a CUDA device the inference server
  gathers the round into pinned uint8/bool buffers, uploads them non-blocking, casts on the
  device, and brings the outputs back into pinned float32 buffers with one synchronisation
  (`Staging` in `inference.py`, `forward_masked` on the nets; `predict_batch` is unchanged for
  CPU callers). 1.03 → 0.84 ms per round on a T4 at batch ~65. The loop is still sequential;
  pipelining (upload round i+1 while round i computes) is the reserved follow-up these buffers
  are for. The shared-memory carrier (step 4) is deferred: it saves only the socket copies, not
  the message count, and does not interact with staging.

## Weight pickup

- **Pull** (default): a server checks the store between batches and swaps at a batch boundary.
- **Push**: the store notifies on publish; the server pauses in-flight work, loads, resumes
  (the vLLM weight-update pattern). For 3B–7B models the transfer should be a GPU-to-GPU
  broadcast from the trainer; the store still holds the canonical copy for late joiners,
  evaluators and resume.
- Publication cadence is a knob and part of lag control; "every step" is not viable at 14 GB
  per copy.

## Knobs and invariants

| knob | meaning | sync-loop equivalent |
|------|---------|----------------------|
| `replay_ratio` r | samples consumed / samples generated; each position is used r times on average | `passes × window` (steps are computed over the whole window every iteration: 0.5 × 30 = 15 on uttt_10; AlphaZero ≈ 1) |
| `window` W | games kept in the buffer; sets how stale targets are (avg age ≈ W/2 regardless of r) | `--window × games_per_iter` |
| `max_version_lag` | how many versions behind the trainer a server may still answer with (checked by the server; with pull at every round boundary it only bites when a load fails) | 0 by phasing: actors never play while the trainer trains |
| `max_owed_batches` | how far the trainer may fall behind the budget before generation pauses (the replay process stops taking games; actors block on the full ingest queue) | — (phasing) |
| `min_positions` | buffer size before the trainer's first step | games_per_iter × game length |
| `publish_every` | trainer steps between weight publications | 1 iteration |
| `G` | games per actor; ≈ round-trip latency / CPU work per simulation to keep a core busy | 1 |
| `max_batch`, `max_wait` | server coalescing limits | — |

Invariants enforced:

- trainer steps = r × new positions / batch size (trainer pauses when ahead; the replay
  process simply does not answer its batch request until it is owed);
- generation pauses when the trainer is more than `max_owed_batches` behind;
- server weights ≤ `max_version_lag` behind the trainer (the server stops answering until it
  has reloaded; its actors block on their inboxes);
- the synchronous phasing reproduces `training/loop.py` bit for bit (same seeds ⇒ same games,
  same minibatches, same weights) for any G, K, number of actors and servers, in one process
  or many, when the server evaluates one state per forward pass (`tests/test_sync_loop.py`).

Three knobs, three effects: the window sets target staleness, the replay ratio sets how hard
each position is fitted (overfitting lever), the generation bound keeps the actors' weights
from drifting behind when generation and training run at independent speeds. AlphaZero training is supervised
regression on search targets, so staleness costs target quality and value-target drift, not
gradient correctness (no importance weights needed).

## Why these choices (short)

- **Many games per actor, not one.** One game per actor blocks the core for the whole
  round trip at every leaf (≈ 15 % busy on Ultimate with a local GPU, < 1 % with a 7B model)
  and gives batch size 1 per request. Cross-game parallelism hides latency and forms batches
  at zero cost to search quality. Virtual loss is the second lever and costs quality; it is
  used only if the required batch size cannot be reached otherwise.
- **Buffer, not queue.** A queue is replay ratio 1 FIFO; we need a window sampled at a chosen
  ratio.
- **Servers never wait on actors.** The GPU is the scarcest resource; an actor that is busy
  advancing other games must not stall it.
- **Controller as a component.** Without it, generation and training run at independent
  speeds and either the trainer overfits the window or lag grows without bound.

## Hardware and staging

Current: a 14-core Mac, a few dollars of Modal credit. First version is single machine with
the transport layer abstracted. Reference sizes: AlphaZero's net was ≈ 24M parameters and
it used 5,000 TPUs for self-play against 16 for training; with a 7B model each leaf costs
≈ 300× more, so simulations per move will be tens, not hundreds.

Test games, in order of difficulty: Connect Four (solved; exact-play diagnostic),
Othello 6x6 → 8x8 (primary system test; Edax as external reference; OpenSpiel/PGX
implementations for parity and a vectorised variant), Hex (alternative; no draws, trivially
vectorisable, MoHex reference), Go 9x9 (stretch).

Build order: game & search core with the coroutine interface (step 1, done) → protocol and
queue transport (step 2, done) → actor + inference server, throughput (step 3, done) → replay
buffer process, parameter store with pull, controller, sync driver with the parity test
(step 4, done) → async driver, periodic metrics, steady-state benchmark, first async run
(step 5, done) → monitoring: one ``Stats`` object per process with timed sections (step 6a,
done) and a fixed probe over the snapshot log (step 6b, done) → learners as processes behind a
parallel strategy (step 7a, done) → DDP on gloo, N learners (step 7b, done) → transport upgrade
(uint8 wire, per-pair sockets, slot layout, honest server accounting, GPU pinned staging: done;
shared-memory carrier deferred; addresses as configuration: next) → Ray as the control plane → evaluator → push weights → compiled game
core → multi-node experiments.

## Step 4 (2026-10-19): the loop rebuilt from the components

- `async_az/replay_buffer.py`: `GameReplayBuffer` (window in games, per-position versions, lag
  statistics; storage and sampling inherited from `training/buffer.py`), `run_replay_process`
  (ingest queue from the actors; one duplex pipe per learner; staged mode inserts a committed
  batch of games in index order, the sync driver's need), `ReplayClient`, `PrefetchSampler`
  (a few batch requests in flight; `plan(steps)` draws exactly the step count).
- `async_az/params.py`: `ParameterStore`, a directory of `v000012.pt` files with the version
  inside each file, a shared newest-version counter and per-server loaded-version slots so a
  driver can wait until every server serves version v. `InferenceServer.maybe_reload()` pulls
  between rounds.
- `async_az/controller.py`: `Controller`, counters and the two bounds above; `sync_steps` is
  the serial loop's step formula.
- `async_az/sync_loop.py`: `train_sync(cfg, mode)`; `local` runs everything in one process
  (the server shares the trainer's network object), `mp` runs actors, servers and the replay
  process as processes with the learner in the parent. Parity: local = `training.loop.train`
  and mp = local, bit for bit, on TicTacToe.
- Actor: explicit `(index, seed)` game lists, `GameRecord.index`, an `on_block` hook (the
  single-process way to run the server), a persistent process mode driven by commands.
  The loop now always blocks after posting: once every live slot is out on a request there
  is nothing to advance, and the earlier non-blocking branch could only spin (it did, once a
  group's games had all finished).
- Trap recorded: with `spawn`, the parent must keep every queue/semaphore it hands to a child
  referenced until the child has imported and opened it by name; `Process.start()` drops the
  parent's references to the arguments.

## Step 5 (2026-10-19): the free-running driver

- `async_az/async_loop.py`: `train_async(cfg)`. Actors play forever on whatever version
  their server holds, the replay process inserts games on arrival, servers pull at every
  round boundary, the trainer (the driver process) receives a batch, steps, and publishes
  every `publish_every` steps until a step or wall-clock budget is spent. Metrics per
  published version; a resume bundle every `ckpt_every` versions.
- Controller placement: inside the replay process (`run_replay_process(controller=...)`).
  It sees every position that enters and every batch that leaves, so the budget is a local
  inequality: a sample request is queued and answered only when owed, in *rounds* (one
  batch to every connected learner or none), so data-parallel learners agree on their step
  count by construction. The trainer never asks permission; its request just takes longer.
  Learners stay symmetric, no new shared state, and it degrades to a network service with the
  rest of the replay service on several nodes. The brake on the other side is
  `max_owed_batches`: when the trainer is that far behind, the service stops taking games
  and the actors block on the full ingest queue. `max_version_lag` is checked by each server
  against the store (it refuses to answer until reloaded); with pull at every round boundary
  it only bites when a load fails.
- `async_az/stats.py`: `Snapshot`, `Reporter`, `StatsLog`. Every process emits cumulative
  counters on a timer, checked at the top of its own loop; every blocking wait is bounded by
  the report period so a stalled process still reports. Step-based emission was rejected:
  the loops' steps differ in meaning and rate by orders of magnitude and the rate depends on
  load (an idle server round takes microseconds), and a process blocked in a wait does not
  step. Cumulative counters, never deltas: the collector differences consecutive snapshots.
- Steady-state benchmark mode (`throughput.py --steady WARMUP WINDOW`): slots always
  refilled, numbers are snapshot differences over the window; the fixed-count tables above
  include a ramp-down tail where slots empty one by one.
- Trap recorded: a child with unflushed `mp.Queue` puts blocks at exit until a reader takes
  them, and its feeder thread holds the queue's write lock meanwhile, so every other writer
  of that queue blocks too. It bit at shutdown with 8 actors: the actors' last requests
  (17 KB each on Ultimate) overflowed the 64 KB request pipe after the servers had stopped
  on the same event. Shutdown order is therefore: stop the actors and let them exit while
  the servers still drain requests, the replay process the ingest queue and the collector
  the reports; then stop the replay service and the servers. One actor never hit it (two
  requests fit in the pipe), which is why the fixed-count benchmark never showed it.

**Step 5 (2026-10-19), steady state (10 s warm-up, 30 s window, slots always refilled),
Ultimate, 100 sims, MLP 3x512, queue transport:**

| actors | servers | config | games/s | pos/s | actor idle | server idle / transport / forward | mean batch |
|---|---|---|---|---|---|---|---|
| 1 | 1 | G=48, K=2 | 1.82 | 104 | 12 % | 67 / 24 / 8 % | 46 |
| 1 | 1 | G=48, K=4 | 1.75 | 100 | 11 % | 61 / 30 / 8 % | 40 |
| 4 | 1 | G=32, K=2 | 6.82 | 381 | 22 % | 8 / 56 / 35 % | 28 |
| 4 | 2 | G=32, K=2 | 6.22 | 347 | 22 % | 35 / 45 / 20 % | 28 |
| 8 | 1 | G=32, K=2 | 8.60 | 492 | 46 % | 24 / 37 / 38 % | 40 |
| 8 | 2 | G=32, K=2 | 8.59 | 492 | 47 % | 40 / 37 / 22 % | 38 |

Same picture as the fixed-count tables, with the tail removed: one actor is 1.3× the serial
loop here (the fixed-count 2.2 was flattered by the single-actor server having the machine
to itself; this run shared it with nothing either, so the difference is run-to-run noise of
about 15 %, which is the resolution of a 30 s window). Eight actors plateau with the actors
idle half the time and a second server changing nothing: the shared request queue again.
Transport v2 is the next thing to measure against this table.

*Caveat found 2026-10-20:* games/s and pos/s count **finished** games, so they lag the system
by one game duration, and with 256 games in flight a game took ~30 s here: the 8-actor rows
(10 s warm-up, 30 s window) counted roughly one generation of games (exactly 256 both times),
not a rate. Rechecked with a 120 s warm-up, a 60 s window and the instantaneous states/s
(leaf evaluations posted by the actors):

| actors | servers | config | states/s | games/s | pos/s | actor idle | server idle / transport / forward | mean batch |
|---|---|---|---|---|---|---|---|---|
| 4 | 1 | G=32, K=2 | 34 400 | 6.6 | 376 | 21 % | 6 / 59 / 35 % | 28 |
| 8 | 1 | G=32, K=2 | 40 500 | 7.2 | 411 | 51 % | 26 / 35 / 38 % | 38 |
| 8 | 2 | G=32, K=2 | 40 300 | 8.2 | 467 | 51 % | 40 / 38 / 22 % | 37 |

The conclusion stands (8 actors give 1.18× the states/s of 4; the second server changes
nothing; actors wait half the time while the server idles a quarter to 40 % of it), the
games/s figures were off by 10–15 %. Rule for the benchmark: WARMUP must exceed a few game
durations *under load*, and states/s is the number to compare.

**Experiments (2026-10-20), 1 server, steady state, 120 s warm-up where marked †, else 30 s
warm-up and 60 s window, Ultimate, 100 sims.** Questions: how G and K affect actor and server
idleness with a tiny net (MLP 2x256, forward 3–11 % of server time) and with a net that makes
the server eval-bound (MLP 4x2048, 13.6M params, 1.6–2.0 ms per forward at batch 8–32 on one
thread: weight streaming dominates, so the batch is almost free), and how actors scale on
the latter.

*G sweep, K=4, 1 actor, MLP 2x256:*

| G | games/s | pos/s | actor idle | server idle / I/O / eval | mean batch | requests/s |
|---|---|---|---|---|---|---|
| 12 | 2.11 | 119 | 17 % | 6 / 83 / 11 % | 6.6 | 3 645 |
| 24 | 2.48 | 140 | 9 % | 8 / 85 / 7 % | 12.3 | 2 064 |
| 36 | 2.51 | 142 | 6 % | 17 / 78 / 5 % | 18.7 | 1 421 |
| 48 | 2.44 | 137 | 7 % | 53 / 43 / 3 % | 33.8 | 1 064 |
| 60 | 2.14 | 120 | 4 % | 61 / 35 / 4 % | 31.0 | 864 |
| 36 † | 2.39 (12 345 states/s) | 135 | 6 % | 12 / 82 / 5 % | 18.4 | |
| 60 † | 2.49 (12 543 states/s) | 141 | 5 % | 60 / 36 / 3 % | 33.9 | |

Actor idle falls with G as expected; server idle *rises* because the server's time is 80–90 %
transport (unpickling and replying per request), which larger groups amortize. The apparent
dip at G=60 was the warm-up artifact above (†: flat). The process is actor-bound from G≈24.

*K sweep, G=60, 1 actor, MLP 2x256:* K = 4, 5, 6, 10, 12, 15 (group size 15 → 4) gives
2.12–2.17 games/s throughout, actor idle 4 → 9 %, server idle 61 → 47 %, server I/O 35 → 50 %,
requests/s 864 → 2 974, **mean batch 30–35 for every K**: the server's 2 ms collection window
gathers several groups per round, so smaller groups never reach it as smaller batches, only as
more messages per batch. The extra per-message cost lands on the server, which had the slack.

*G sweep, K=4, 1 actor, MLP 4x2048:*

| G | games/s | pos/s | actor idle | server idle / I/O / eval | mean batch | requests/s |
|---|---|---|---|---|---|---|
| 12 | 0.47 | 26 | 74 % | 1 / 6 / 93 % | 6.0 | 897 |
| 24 | 0.86 | 49 | 52 % | 3 / 6 / 91 % | 12.0 | 853 |
| 36 | 1.23 | 70 | 30 % | 6 / 7 / 86 % | 18.1 | 831 |
| 48 | 1.57 | 90 | 33 % | 44 / 22 / 33 % | 43.9 | 663 |
| 60 | 1.96 | 113 | 28 % | 43 / 25 / 33 % | 50.4 | 574 |

Server-bound up to G=36 (batch = group size, eval ≥ 86 %), throughput ∝ G. Between G=36 and 48
the cost per round drops (batch ≥ 32 hits a cheaper path, see the forward timings) and the
server gains 44 % slack.

*Actor sweep, G=48, K=4, MLP 4x2048, 1 server, 120 s warm-up:*

| actors | states/s | games/s | pos/s | actor idle | server idle / I/O / eval | mean batch |
|---|---|---|---|---|---|---|
| 1 | 7 967 | 1.57 | 88 | 34 % | 43 / 24 / 32 % | 45 |
| 2 | 14 345 | 2.74 | 154 | 34 % | 10 / 33 / 56 % | 47 |
| 4 | 22 895 | 4.83 | 274 | 42 % | 1 / 14 / 84 % | 58 |
| 8 | 20 023 | (0.58) | (31) | 74 % | 14 / 15 / 71 % | 69 |

Linear to 4 actors, where the server saturates (1 % idle, 84 % eval). Eight actors are *worse*
than four: states/s −13 % while the server idles 14 % and every actor waits three quarters of
the time (games/s in brackets is the lagging count: 384 games sharing a saturated server advance
~0.5 positions/s each, a game lasts ~110 s, and the window still sat inside the first generation;
at ~90 states per position the row is ≈220 pos/s ≈ 3.9 games/s). The mechanism is the shared
request queue: one 64 KB pipe and one write lock, so about five 13 KB requests fit between
rounds (hence the batch ceiling near 69 states) and eight blocked writers hand the lock around
while the server finds nothing to take. This is the concrete number transport v2 has to beat.

*Same 8 actors with one request queue per server (`--split`, actors assigned round-robin),
2 servers, 120 s warm-up:*

| net | config | states/s | games/s | actor idle | server idle / I/O / eval | mean batch | vs shared queue |
|---|---|---|---|---|---|---|---|
| 3x512 | G=32, K=2 | 61 800 | 12.0 | 25 % | 9 / 53 / 38 % | 28 | 1.52× (40 300) |
| 4x2048 | G=48, K=4 | 27 600 | 6.3 | 62 % | 12 / 12 / 75 % | 63 | 1.38× (20 000) |

The queue cap is per queue, not per server: two queues carry 1.5× the states. The small-net
servers are then nearly saturated again, 53 % of their time unpickling requests, which is the
cost only a shared-memory payload removes. The big-net pair reaches 27.6k, not 2 × 22.9k:
each server's forward takes 1.6× longer when two run concurrently (3.4 vs 2.1 ms per round),
most likely cache or memory-bandwidth contention between two 54 MB weight streams, or 11 busy
processes on 10 performance cores; a property of this CPU-only box, not of the design.

**Step 6a (2026-10-23), timing through one object.** Every process keeps a ``Stats``
(`async_az/stats.py`) with sections and counters declared at construction; a section is timed
with ``with stats.time("eval"):``, the main loop with ``with stats.run():``. Sections nest
exclusively (a parent's seconds exclude its children) and, with the untimed remainder,
partition ``t_total``; a snapshot includes the elapsed part of an open section, so one taken
mid-wait is right. Durations come from ``perf_counter`` (monotonic, per process; the wall
clock is adjustable and a sum of thousands of wall-clock differences inherits every
adjustment), snapshot timestamps from ``time.time`` (the only clock comparable across
processes). The clock is a constructor argument, which is where CUDA events will plug in.
Sections: actor ``wait``; server ``eval`` (nested in) ``io``, ``idle``, ``reload``, ``version_lag_wait``
(its reloads now booked once, as ``reload``, where before they were counted in both); replay
``sample``; trainer ``wait`` (inside the prefetch sampler, which the driver's trainer object
owns). The two stats dataclasses and all hand-rolled timing are gone; the stats queues carry
snapshot dicts. Same definitions, same columns: G=48 K=2 rerun after the change gives 20.4k
states/s, actor work 57 %, server eval/io/idle 84/13/3 %, batch 61.6, trainer 13 % stepping at
39.9 ms/step, replay 1.89 ms per batch, against 21.1k, 58 %, 84/13/2 %, 61.3, 15 %, 37.7 ms and
1.88 ms before: within run-to-run noise.

**Step 6b (2026-10-23), the probe.** `async_az/probe.py` is the one definition of how the
system spent a window: `probe(log, t0, t1)` differences every process's snapshots at the
edges and aggregates per kind, counters summed, seconds as mean over processes with min and
max kept so a straggler shows, gauges (buffer size, ages, owed) read at the window's end. The
generic layer knows no section names: `t_*` is a section, `on_*` a state, `t_total` the loop
time, the rest of `t_total` the untimed remainder. On top: states/s, pos/s, games/s, req/s,
states per position, batch, rounds/s, eval per round, steps/s, ms per step, ms per batch,
realized replay ratio, and the verdict (the kind with the smallest idle share is the
bottleneck). `format_probe` prints it, `flatten` makes a flat dict. Consumers: the driver's
per-version metrics row (its old hand-built rates are gone; rows carry `t0`/`t1` so the saved
`snapshots.jsonl` can be re-probed over the same window and gives the same numbers, which a
test checks), `analysis/async_az/probe.py run --preset small|large` (the standard runs; one
JSON line per run tagged with commit and host in `analysis/async_az/results/probe.jsonl`),
`probe read <snapshots.jsonl>` (post hoc), and `throughput.py --steady`, which prints the same
block. Added for it: the replay process's `ingest` section and `braked` state (`Stats.state`:
a condition held across iterations, overlapping sections, outside the partition), and the
trainer reporting on the timer from inside the sampler's wait, so its line has the same
resolution as the others. Presets: Ultimate, 100 sims, 4 actors × G48 K2, 1 server, batch
256, ratio 4, publish every 20, trainer on 2 threads; `small` = MLP 2x256, `large` = 4x2048;
120 s warm-up, 60 s window. Baseline (this commit):

| preset | states/s | pos/s | games/s | actor work / wait | server eval / io / idle | batch | eval/round | trainer train / wait | ms/step | replay sample / ingest | sampled age | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| large (4x2048) | 20 672 | 241 | 4.76 | 34.9 s (58 %) / 25.2 s | 50.5 / 7.5 / 1.7 s (84 / 12 / 3 %) | 61.0 | 2.47 ms | 9.8 s (16 %) / 50.6 s | 44.5 | 0.4 s / 1.3 s | 17.6 | server (3 % idle) |
| small (2x256) | 34 488 | 378 | 7.51 | 51.3 s (85 %) / 8.8 s | 6.8 / 38.5 / 14.5 s (11 / 64 / 24 %) | 44.0 | 0.14 ms | 1.6 s (3 %) / 57.9 s | 4.8 | 0.7 s / 1.2 s | 28.1 | actor (15 % idle) |

(The JSON lines carry the commit tag of the tree they ran on, d68979a plus this change.) The
two rows say the same thing as the sweeps: with the large net the server is saturated and
everything else waits on it; with the small net the actors are the limit and the server's
time is two thirds transport. Those two lines are what transport v2 is measured against.

**Report (2026-10-23).** `uv run python -m analysis.async_az.report` writes
`analysis/async_az/results/report.html`, a self-contained page (data embedded, no server):
*Runs*, one row per probe run with every flattened probe field as an optional column,
grouping by preset, sorting, deltas against a chosen baseline row (the earlier full-system
sweep rows are converted to the same schema); *Run detail*, a run's `snapshots.jsonl`
resampled onto a 1 s grid (cumulative counters interpolated at the bin edges, then
differenced) into per-interval rates and shares, plotted over time with per-process lines for
the idle shares, and for a chosen window the distribution of each series (mean, median, p10,
p90, std), which the two-edge probe cannot give. Logs are found from the `snapshots` path in
each probe row; `--log name=path` adds others.

*Full system (2026-10-20): 4 actors, 1 server, replay process, trainer (2 torch threads), MLP
4x2048, batch 256, replay ratio 4, publish every 20 steps, 120 s warm-up, 60 s window
(the full-system sweep, since absorbed into `analysis/async_az/probe.py`). Times are seconds of
the 60 s window, per process:*

| G | K | states/s | pos/s | req/s | actor work / wait | server eval / io / idle / reload | batch | eval per round | trainer train / wait | steps | replay sampling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | 2 | 15 958 | 171 | 1 330 | 27.3 (46 %) / 32.6 | 52.6 (88 %) / 6.4 / 0.2 / 0.3 | 42 | 2.31 ms | 6.4 (11 %) / 53.4 | 160 | 0.3 |
| 24 | 4 | 15 714 | 168 | 2 619 | 25.2 (42 %) / 34.7 | 50.9 (85 %) / 8.0 / 0.4 / 0.3 | 42 | 2.30 ms | 6.3 (10 %) / 53.8 | 160 | 0.3 |
| 24 | 8 | 15 121 | 166 | 5 040 | 25.2 (42 %) / 34.8 | 48.0 (80 %) / 11.4 / 0.4 / 0.2 | 42 | 2.20 ms | 6.0 (10 %) / 55.0 | 160 | 0.3 |
| 36 | 4 | 18 088 | 181 | 2 010 | 30.5 (51 %) / 29.6 | 51.2 (85 %) / 7.8 / 0.8 / 0.2 | 48 | 2.26 ms | 6.1 (11 %) / 50.3 | 160 | 0.3 |
| 48 | 2 | **21 141** | 265 | 881 | 34.6 (58 %) / 25.5 | 50.2 (84 %) / 7.5 / 1.5 / 0.3 | 61 | 2.44 ms | 9.0 (15 %) / 52.4 | 240 | 0.5 |
| 48 | 4 | 20 458 | 253 | 1 705 | 33.5 (56 %) / 26.4 | 48.7 (81 %) / 8.7 / 2.3 / 0.3 | 59 | 2.32 ms | 9.1 (14 %) / 57.4 | 240 | 0.4 |
| 48 | 8 | 16 221 | 170 | 2 703 | 26.1 (44 %) / 33.9 | 42.5 (71 %) / 9.2 / **7.6** / 0.2 | 50 | 2.20 ms | 6.0 (10 %) / 53.8 | 160 | 0.3 |
| 60 | 4 | 18 154 | 201 | 1 210 | 30.6 (51 %) / 29.5 | 44.3 (74 %) / 8.2 / **6.8** / 0.3 | 65 | 2.64 ms | 7.0 (12 %) / 51.4 | 180 | 0.3 |

Trainer: 38–40 ms per step on 2 threads; it trains 10–15 % of the time and waits for the
budget the rest, as configured (ratio 4 × ~250 pos/s = 4 steps/s). Replay sampling is 1.8 ms
per batch, under 1 % of its time. The server is the bottleneck in every row (eval 71–88 %,
2.2–2.6 ms per round); the trainer costs it about 10 % of states/s against the no-trainer
row (22.9k at G=48 K=4), from sharing memory bandwidth with a 54 MB net being trained. Two
rows show the pipe signature again, server idle 7–8 s while the actors wait half the time:
G=48 K=8 (32 requests of 6 states in flight, batch 50 ≈ 8 requests ≈ the 64 KB pipe) and
G=60 K=4 (16 requests of 15 states ≈ 16 KB each, batch 65 ≈ 4 requests ≈ the pipe). The batch
the server can take per round is bounded by what fits in the pipe while it evaluates. Best
here: G=48, K=2.

## Step 7 (2026-10-23): learners as processes, the parallel strategy

Until step 6 the driver process was also the single learner: it built the net, ran
`Trainer.train` on the prefetch sampler and published. Step 7 takes the learner out so that N
of them can share one model (DDP first, with the seam placed so that FSDP or tensor parallel
is a new strategy class and nothing else moves), and makes the driver a pure supervisor.

**Step 7a (2026-10-23), one learner in its own process.** Three pieces:

* `async_az/parallel.py`, the strategy: how a set of ranks collectively hold one model and take
  one step. `setup(rank, world, device, init)`, `wrap(net)` (the module `Trainer` is built on;
  the optimizer is then created from the wrapped module's parameters, which is what a sharded
  strategy needs too; `training/trainer.py` is untouched), `holds_pipe` (which ranks are replay
  consumers: every rank under data parallel, one per replica under tensor parallel, so the
  replay process never learns about ranks), `is_publisher`, `publish(store, version)` (the
  strategy assembles the canonical weights, a gather for a sharded model later), `agree(flag)`
  (the publisher's stop decision made collective, so no rank leaves a collective early),
  `save/load(dir, trainer)` (the model part of a checkpoint), `teardown`. `Single` is the
  trivial case of each and the only strategy in 7a.
* `async_az/learner.py`, the process: seeds, builds the net, wraps, runs the cycle the driver
  used to run (plan `publish_every` batches, train, publish, `published` to replay, report). The
  publisher writes version 0 before anything else and sends `("ready", ...)`; after every
  publish it sends `("cycle", ...)` with losses, replay info and the cycle's edges, and writes
  the checkpoint every `ckpt_every` versions and at the end. Messages travel on the same
  reports queue as the snapshots, so the edge snapshot is in the driver's log before the cycle
  message that asks for the probe over it. The stop condition (`total_steps`, `max_time`) is
  evaluated by the publisher and passed through `agree`; the driver's stop event is checked
  while waiting for a batch and at cycle boundaries, so a learner blocked on the budget leaves
  within a second when the run is torn down.
* the driver (`async_loop.py`): starts the learners first, waits for `ready`, then the replay
  process, the servers (which load version 0) and the actors; consumes cycle messages, builds
  the metrics row (probe over `t0`..`t1`), checks exit codes every second while waiting; holds
  no model and is in no process group. `train_async` still returns `(net, metrics, log)`, the
  net being the last published version loaded from the store. Teardown order: actors, learners,
  then the replay service and the servers; the replay process now runs until its stop event
  (learners come and go, a learner's pipe closes with its process). Config: `learners` (1 in
  7a), `strategy`, `learner_threads` (what the preset runner's `--learner-threads` sets; it used
  to set the driver's torch threads), `devices` (a map by role, one device string per process;
  a `cuda:N` entry spawns the child masked to that GPU, which it sees as `cuda`; all `cpu` here
  and untested on a GPU).

The checkpoint is a directory written whole (`checkpoint.tmp` built beside, swapped in,
the old one removed): `model/net.pt` and `model/optimizer.pt` by the strategy, `run.json`
(version, step, controller counters, config) and `buffer.pt` (the replay window) by the
publisher. Resume is not built; the layout is what it and a distributed checkpoint build on.

Parity: the async driver is timing-dependent (games arrive in wall-clock order), so two runs
of the old driver already differ in losses from the first version on; the new driver's losses
and positions per version sit inside that spread on the tictactoe test config, the replay
RNG stream and the budget accounting are unchanged, and `samples_consumed` per version is
identical. The preset rows below are the comparison for the large runs.

| preset | driver | states/s | pos/s | games/s | actor work / wait | server eval / io / idle | batch | eval/round | learner train / wait | ms/step | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large (4x2048) | step 6b (learner in the driver) | 20 672 | 241 | 4.76 | 58 % / 42 % | 84 / 12 / 3 % | 61.0 | 2.47 ms | 16 % / 84 % | 44.5 | server (3 % idle) |
| large (4x2048) | step 7a (learner process) | 20 179 | 235 | 4.44 | 56 % / 44 % | 84 / 12 / 3 % | 63.0 | 2.62 ms | 16 % / 84 % | 44.0 | server (3 % idle) |
| small (2x256) | step 6b | 34 488 | 378 | 7.51 | 85 % / 15 % | 11 / 64 / 24 % | 44.0 | 0.14 ms | 3 % / 97 % | 4.8 | actor (15 % idle) |
| small (2x256) | step 7a | 35 007 | 386 | 7.69 | 85 % / 15 % | 11 / 64 / 24 % | 44.3 | 0.14 ms | 3 % / 97 % | 5.3 | actor (15 % idle) |

Same machine, same presets (learner on 2 threads); the 7a rows are tagged 8b77cf9 plus this
change in `probe.jsonl`. One more process (the driver now idles on a queue next to the
learner) costs nothing measurable; the differences are run-to-run noise.

**Step 7b (2026-10-23), DDP on gloo, N learners.** The second strategy, `DDP` in
`parallel.py`: `setup` joins the process group (backend from the config, gloo on CPU; the
rendezvous is a free localhost port the driver picks; every collective has a 300 s timeout so a
hung rank does not hold the others for gloo's default half hour), `wrap` returns
`DistributedDataParallel(net)`, which broadcasts rank 0's weights at construction and averages
gradients inside `backward`, so `Trainer` is built on the wrapper and knows nothing. Added to the
seam for it: `local_batch` (the configured `batch_size` is the global batch; each rank requests
its share, with a divisibility check, so one and N learners do the same arithmetic and the
replay budget counts the same samples per step) and `mean_over_ranks` (the reported losses are
the average over the ranks' sub-batches, one small all-reduce per cycle). `agree` is a broadcast
from rank 0. The replay process is untouched: one pipe per rank, rounds as before; the
all-reduce inside `backward` keeps the ranks within one step of each other, and a round gives
every rank its batch of that step at once, so no rank waits in a collective for another's
budget. `strategy` is now optional in the config: single for one learner, ddp for more; the
preset runner takes `--learners`. The probe reports steps and ms per step per rank (the ranks
step in lockstep, so summed counters would be N times the step count; `trainer_steps` in the
flat row stays the sum). Tests: the strategy alone with two spawned ranks on CPU (deliberately
different initial weights become equal at wrap, stay equal after steps on different data, losses
averaged, rank 1's False becomes rank 0's True through `agree`; a note in the test: tensors put
on a multiprocessing queue go through torch's shared-memory reduction and stall the child's
exit for minutes, so the test ships numpy arrays), the driver with two learners (steps in
lockstep, samples consumed = steps × global batch, per-rank probe numbers), and the learning
test parametrized over one and two learners (two DDP learners: raw net no-loss 0.97, conversion
1.00; same as one). Preset rows, two learners against one on the same machine:

| preset | learners | states/s | pos/s | actor wait | server eval / io / idle | learner train / wait | ms/step (per rank) | bottleneck |
|---|---|---|---|---|---|---|---|---|
| large (4x2048) | 1 | 20 179 | 235 | 44 % | 84 / 12 / 3 % | 16 % / 84 % | 44.0 | server (3 % idle) |
| large (4x2048) | 2 (DDP, gloo) | 20 251 | 234 | 43 % | 83 / 13 / 3 % | 23 % / 77 % | 62.6 | server (3 % idle) |
| small (2x256) | 1 | 35 007 | 386 | 15 % | 11 / 64 / 24 % | 3 % / 97 % | 5.3 | actor (15 % idle) |
| small (2x256) | 2 (DDP, gloo) | 32 915 | 367 | 16 % | 11 / 63 / 25 % | 2 % / 98 % | 4.1 | actor (16 % idle) |

As expected on this machine: throughput is set by the budget and the actors, so two learners
change nothing there; the step rate is identical (3.65/s large, ~6/s small) because the budget
grants it. What the rows do measure is the cost of the all-reduce on gloo: a rank's step on
half the batch takes 62.6 ms for the large net against 44.0 ms for the whole batch on one
rank, so the all-reduce of its 13 M parameters (50 MB) costs about 40 ms per step, more than
the half-batch compute it saves; for the small net the step shrinks (5.3 → 4.1 ms) because
there is almost nothing to reduce. The two-learner path is therefore verified for structure and
correctness (the learning test), not for speed; the speed question belongs to a GPU and nccl.

**GPU readiness and the Modal entry point (2026-10-23).** Three device paths were added
without touching the trainer: `predict_batch` moves its inputs to the net's device and its
outputs back to host numpy; `PrefetchSampler(device=...)` hands minibatches back as tensors on
the learner's device, so `Trainer`'s `torch.as_tensor` is a no-op; the DDP strategy creates
its own tensors (`agree`, `mean_over_ranks`) on the group's device and makes the masked GPU
the current device, as nccl needs. None of it is exercised on a GPU yet. `infra/modal_app.py`
gained a second image with the CUDA torch wheel and `run_gpu` (`--gpu`, `MODAL_GPU` such as
`T4:4`): the whole async system runs in one container and assigns GPUs to processes through
its device map; the preset runner takes `--backend`, `--learner-devices`, `--server-devices`
(plumbing checked on CPU with explicit lists). The first probe (two learners on GPUs 0 and 1,
two servers on 2 and 3, the large preset, nccl) is a smoke test of the device paths and a
measurement of the nccl all-reduce against the 62.6 ms gloo step, not a throughput run: the
shared request queue and small batches per round bound the server side the same way as on
CPU. The launch line is in the module docstring; it spends credit and is run only on request.

**First GPU probe (2026-10-23), Modal, four T4s in one container, 16 vCPUs.** Large preset,
two learners on GPUs 0 and 1 (nccl), two servers on GPUs 2 and 3, four actors; 3.3 min of GPU
time, about $0.20 of credit including the image build. Every device path worked on the first
try: masked GPUs, nccl rendezvous and collectives, GPU servers, the learner's device tensors,
outputs on the volume. The numbers (the 150..180 s window; the 120 s warm-up fell inside the
first-generation plateau because the container's actors are slower, see below):

| where | actors | states/s | states/s per actor | server eval / io / idle | batch | eval/round | per state | learner ms/step (per rank) | bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| laptop, 1 CPU server, 2 learners gloo | 4 | 20 251 | 5 060 | 83 / 13 / 3 % | 61 | 2.52 ms | 41 µs | 62.6 (batch 128) | server |
| Modal T4:4, 2 GPU servers, 2 learners nccl | 4 | 9 543 | 2 390 | 19 / 18 / 61 % | 31 | 1.25 ms | 40 µs | 31.0 (batch 128) | actor |

Three readings. (1) The actors are the limit: a container vCPU runs the Python search at
half the laptop core's speed, and four actors cannot feed even one GPU. (2) At batches of 31
states per round a T4 costs the same 40 µs per state as the laptop CPU at batch 61: the GPU
is latency-bound and 61 % idle. Both say the same thing as the CPU sweeps: a GPU server needs
many more actors per server, which is more cores and more request traffic through the
transport, i.e. the shared-queue cap (~40k states/s) and transport v2 are the next wall, now
with a GPU behind it. (3) The learner step with nccl on a T4 is 31 ms per rank at batch 128
against 62.6 ms with gloo on the laptop; the learner was 94 % idle either way, so this is a
cost, not a rate. Snapshots in `checkpoints/gpu_probe_1/` (volume `async/gpu_probe_1`), the
row in `probe.jsonl` tagged `gpu: T4:4 (modal)`, and the run is in the report's detail view.

**Later GPU probes (2026-10-24, after transport steps 1-2)** are logged in `docs/transport_upgrade.md`:
with sockets 8 actors no longer wait on the T4 servers (3 %); with Modal's maximum of 40 cores
and 32 actors the two T4 servers reach 83k states/s and 4 368 trained samples/s (batch 77 at
1.1 ms per round, 14 µs per state, servers 1 % idle, learner 40 % busy), a third server with 8
actors adds nothing because the actors are the limit. On GPUs the remaining server time is
per-message io (31 %) and reloads (10 % at `publish_every` 20), the transport's step 3 and the
push-weights item.

**Learning test (2026-10-23).** `tests/test_async_learns.py` is the outcome check for the
assembled system: tictactoe through `train_async` for 8000 steps (about 70 s here), then the
raw policy head and a 100-sim search agent against minimax (random optimal moves) from the
empty board as both colours (no-loss rate) and from six forced-win positions (conversion).
Calibration and thresholds are in the file's docstring; the raw net is the informative agent
because search converts won positions long before the net can. Marked `slow`, excluded from
the default run (`uv run pytest -m slow` runs it); run it before committing a change to the
system and with every learner configuration, since it is the check that N learners learn as
one. A side finding: the search agent loses a few percent of games even with a perfect raw
policy, because minimax's edge openings are off the self-play distribution and the policy
prior starves the search of the refutation; a search question for later.

**First async run (2026-10-19), Ultimate, 8 min wall clock each, same machine, scored on the
fixed 1000-game dataset from uttt_8 it90 (400-sim targets):** MLP 2x256, 100 sims, batch 256,
window 1500 games, replay ratio 4 (serial: 100 games/iteration, window 15, passes 4/15).

| | processes | positions generated | steps | games/s | held-out policy CE | held-out value MSE |
|---|---|---|---|---|---|---|
| serial loop | 12 self-play workers, each with its own net | 359k | 5021 | 14.4 | 1.886 | 0.648 |
| async driver | 8 actors (G=32, K=2), 2 servers, replay, trainer | 224k | 3500 | 9.7 | 1.914 | 0.634 |

Same learning per wall clock within noise, from 60 % more data on the serial side. The
async budget held exactly (3500 steps = 4 × 224k / 256); the trainer waited 96 % of the
time, the actors 44 %, the servers were idle 53 %: the shared request queue is the limit,
as the steady-state table says, and on a CPU-only box 12 workers each running their own
small net simply have no transport. Lag statistics behaved: mean sampled age 13–14
versions at a publish every 50 steps, i.e. about a window's worth. Found on the way: the
replay process spent 6.5 ms per minibatch re-concatenating the whole window because every
game arrival invalidated the buffer's cached view (the serial loop only inserts between
iterations); sampling now gathers rows block by block when insertions are interleaved
(`training/buffer.py`), identical values, no concatenation.

## Measurements

All on the 14-core Mac (10 performance cores), Ultimate, 100 sims, MLP 3x512 on CPU, queue
transport (`MPTransport`), 48 games per actor (so G is capped at 48 live games),
`analysis/async_az/throughput.py`. "Server idle / transport / forward" splits a server
process's time into rounds that found nothing, pickling + unpickling + splitting, and the
forward pass. Actor idle is time blocked on the inbox with nothing to advance.

**Step 3a (2026-10-19), one actor, one server: how many games hide the round trip?**

| config | games/s | actor idle | mean batch |
|---|---|---|---|
| serial loop (reference) | 1.35 | – | – |
| G=1, K=1 | 0.71 | 69 % | 1.0 |
| G=8, K=2 | 1.60 | 34 % | 7.0 |
| G=32, K=2 | 2.13 | 18 % | 23 |
| G=48, K=2 | 2.24 | 12 % | 37 |
| G=48, K=4 | 2.25 | 9 % | 25 |

One game per actor halves throughput (the core waits on every round trip); ~8 games recover
the serial speed; 32–48 games give 1.6× serial on one core because the forward pass moves
to the server process.

**Step 3b (2026-10-19), K sweep and server time split, one actor:**

| config | games/s | actor idle | server idle / transport / forward | mean batch | requests |
|---|---|---|---|---|---|
| G=48, K=2 | 1.91 | 13 % | 55 / 34 / 11 % | 33 | 12.5k |
| G=48, K=8 | 1.91 | 7 % | 32 / 52 / 16 % | 20 | 47.7k |
| G=48, K=48 (a request per state) | 1.47 | 16 % | 36 / 50 / 14 % | 18 | 255k |

- Deeper pipelining (K=8) removes the actor's wait but costs 4× the messages for the same
  throughput; a request per state (K=G) costs 23 % throughput. Message *count*, not message
  size, is the cost, so K stays a knob and G/K ≈ 6–16 states per request is the useful range.
- The server spends more time in transport (pickle/unpickle) than in the forward pass, even
  on CPU. With a GPU the forward pass shrinks and transport dominates completely: a server is
  then bounded by messages per second, not states per second. Few large messages, and
  payload in shared memory, is the answer.

**Step 3c (2026-10-19), many actors and servers, G=32, K=2:**

| actors | servers | request queue | games/s | actor idle | server idle / transport / forward | mean batch |
|---|---|---|---|---|---|---|
| 1 | 1 | shared | 2.13 | 18 % | – | 23 |
| 2 | 1 | shared | 3.88 | 15 % | – | 17 |
| 4 | 1 | shared | 5.82 | 27 % | 9 / 46 / 45 % | 20 |
| 4 | 2 | shared | 5.76 | 27 % | 30 / 44 / 26 % | 20 |
| 8 | 1 | shared | 7.62 | 50 % | – | 34 |
| 8 | 2 | shared | 7.90 | 47 % | 45 / 34 / 21 % | 31 |
| 8 | 2 | one per server | 10.76 | 29 % | 8 / 48 / 44 % | 22 |
| 8 | 4 | one per server | 11.16 | 24 % | 17 / 51 / 31 % | 19 |

With one shared request queue, throughput plateaus around 8 actors while actors sit idle
half the time and the servers are idle too, whatever K, request size or server count. A
second server does not help, so the servers are not the bottleneck: the shared
`multiprocessing.Queue` is. Its write lock serialises the actors' feeder threads
(`analysis/async_az/transport_bench.py`):

| transport | message | 1 → 1 | 4 → 1 | 8 → 1 | 8 → 2 |
|---|---|---|---|---|---|
| one shared `mp.Queue` | 17 KB request | 84k/s | 15k/s | 7.7k/s | 8.9k/s |
| one shared `mp.Queue` | 40 B descriptor | 108k/s | 24k/s | 12.5k/s | 12.2k/s |
| one `Pipe` per pair + `connection.wait` | 17 KB request | 120k/s | – | 20k/s (one reader unpickles everything) | 139k/s |
| one `Pipe` per pair + `connection.wait` | 40 B descriptor | 207k/s | – | 156k/s | 162k/s |

(producers → consumers). The rate of the shared queue falls 10× from one writer to eight,
and tiny messages do not rescue it: shared memory *behind the same shared queue* would hit
the same wall. Giving each server its own queue (actors assigned round-robin, no load
balancing) already lifts 8 actors from 7.9 to 10.8–11.2 games/s.

**Transport v2 (design note, to implement after step 4):** one pipe per (actor, server)
pair, single writer and single reader each, so no shared lock; servers multiplex their
actors' pipes with `connection.wait`; the actor chooses a server per request (round-robin
or least loaded), which restores load balancing without a shared queue; descriptors over
the pipes, observations and results in per-actor shared-memory slots. Same `ActorEndpoint`
/ `ServerEndpoint` interface, measured against the tables above. Multi-node: a socket per
pair carries the payload too.
