# Async AlphaZero architecture

Reference design for the GPU-accelerated, asynchronous version of the training system.
Agreed 2026-10-18. The game is deliberately unspecified; the eventual models are 3B–7B
LLMs, so the design is inference-bound by construction.

## Principles

1. **Async by default, sync as a mode.** Game generation and training never wait for each
   other. The off-policiness this creates is a measured, bounded quantity (version lag), and
   lag = 0 is a supported mode that must reproduce the existing serial loop (`training/loop.py`)
   exactly. That parity is the correctness test.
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
| 3 | **Replay buffer** | sliding window of games; insert / sample / evict; per-position version; lag statistics; compact storage + symmetry sampling (as `training/buffer.py`) | train; decide the replay ratio |
| 4 | **Trainer** | optimiser state, gradient steps, emitting `(version, weights)` | talk to actors; sample without the controller's budget |
| 5 | **Parameter store** | canonical versioned weights; publish event; pull and push delivery | block the trainer |
| 6 | **Controller** | the invariant: samples consumed = replay ratio × positions generated; sampled lag ≤ `max_lag`; pauses whichever side is ahead; lag 0 = sync mode | touch data |
| 7 | **Evaluator** | arena vs fixed opponents, head-to-head between versions with opening diversity; one game per worker (latency matters here) | run its own network; it uses the inference servers |
| 8 | **Transport** | request/response framing, actor tags, bounded inboxes (backpressure); shared memory ↔ sockets | leak into any other component's logic |
| 9 | **Metrics & checkpointing** | throughput per stage, queue depths, inbox occupancy, batch fill, lag histogram; save/resume of buffer + trainer + version + controller counters | — |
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
| `replay_ratio` r | samples consumed / samples generated; each position is used r times on average | `--passes` (0.5 on Ultimate; AlphaZero ≈ 1) |
| `window` W | games kept in the buffer; sets how stale targets are (avg age ≈ W/2 regardless of r) | `--window` |
| `max_lag` | upper bound on the version age of sampled data; 0 = sync mode | implicit: window × 1 iteration |
| `publish_every` | trainer steps between weight publications | 1 iteration |
| `G` | games per actor; ≈ round-trip latency / CPU work per simulation to keep a core busy | 1 |
| `max_batch`, `max_wait` | server coalescing limits | — |

Invariants the controller enforces:

- trainer steps = r × new positions / batch size (trainer pauses when ahead);
- sampled version lag ≤ `max_lag` (actors pause when ahead);
- with `max_lag = 0`, `G = 1`, one actor, the system reproduces `training/loop.py` bit for bit
  (same seeds ⇒ same games, same minibatches, same weights). This is the correctness test, in
  the spirit of the serial/process-pool parity test we already have.

Three knobs, three effects: the window sets target staleness, the replay ratio sets how hard
each position is fitted (overfitting lever), the lag bound keeps staleness from drifting when
generation and training run at independent speeds. AlphaZero training is supervised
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

Build order (proposal): game & search core with the coroutine interface → actor + inference
server + transport on one machine, parity test in sync mode → replay buffer service and
controller → parameter store with pull, then push → evaluator and metrics → compiled game
core → multi-node transport.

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
