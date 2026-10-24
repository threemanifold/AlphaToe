# Transport upgrade: working log (throwaway)

Measure, change one thing, measure again. Each step gets a before/after table here; the
durable conclusions move to `async_architecture.md` when the upgrade is done. All numbers:
this laptop unless marked Modal; 120 s warm-up, 60 s window; Ultimate, 100 sims, G48 K2.

## The two standard configurations

Both with **8 actors and 2 servers** (the case where the shared request queue collapsed):

| label | net | what it is bound by today |
|---|---|---|
| `small` | MLP 2x256 | transport: the server spends ~2/3 of its time unpickling requests |
| `large` | MLP 4x2048 | the forward pass: the server is ~85 % eval |

Each configuration is measured two ways:

* **A, actors + servers only** (`analysis.async_az.throughput --steady 120 60 --no-serial`): the
  hot path without a learner. Columns: states/s, states/s per actor, actor wait, server
  eval / io / idle, mean batch.
* **B, full system** (`analysis.async_az.probe run`, 1 learner): the same plus the learner
  and the replay process, the bottleneck verdict, and the realized ratio.

Commands (results land in `analysis/async_az/results/transport/<step>_<config>_<A|B>.log` and,
for B, as tagged rows in `analysis/async_az/results/probe.jsonl`):

    uv run python -m analysis.async_az.throughput --steady 120 60 --no-serial --configs 48x2 --actors 8 --servers 2 --hidden 256 --layers 2
    uv run python -m analysis.async_az.throughput --steady 120 60 --no-serial --configs 48x2 --actors 8 --servers 2 --hidden 2048 --layers 4
    uv run python -m analysis.async_az.probe run --preset small --actors 8 --servers 2
    uv run python -m analysis.async_az.probe run --preset large --actors 8 --servers 2

## The full battery (for later steps)

| # | measurement | tool | isolates | time |
|---|---|---|---|---|
| M1 | transport microbenchmark, messages/s 1→1, 8→1, 8→2, request- and descriptor-sized | `transport_bench.py` | the carrier alone | 1 min |
| M2 | actors + servers only (A above), also 1 and 4 actors | `throughput.py --steady` | the hot path | 15 min |
| M3 | full system presets, 1 learner (B above), twice each | `probe.py run` | standard rows, noise visible | 12 min |
| M4 | Modal T4:4: large, 2 nccl learners, 2 GPU servers, 8 actors | `modal_app.py --gpu` | GPU server batch / eval / idle | 4 min, ~$0.20, on approval |
| M5 | learning test, 1 and 2 learners | `pytest -m slow` | correctness gate | 3 min |

## Implementation steps (one commit each, measured before and after)

0. **Baseline** on the current commit (this file's first tables).
1. **uint8 observations on the wire.** Actor sends encoded planes as uint8; server converts to
   float32 after receipt (on the device once there is one). Payload /4. Watch: mean batch (the
   64 KB pipe ceiling), server io share, the 8-actor rows.
2. **Pair connections.** Server listens on a Unix socket, actors connect; one connection per
   (actor, server); server-side `wait`; least-in-flight server choice. Messages still pickled,
   so this isolates the lock removal. Watch: states/s at 8 actors, server idle. First version
   that works across nodes.
3. **Slot layout as the wire format.** Payload spec from the game's shapes; raw bytes
   (`send_bytes` / `recv_bytes_into`) into a preallocated staging region on the server; no
   pickling. Watch: small-net server io share (64 % today).
4. **Shared-memory carrier.** Per-actor slot regions, descriptors over the pair connection
   (colocated case only). Expect less than step 3; if within noise, off by default.
5. **GPU server staging.** Pinned host buffer, one copy to the device per round, uint8 →
   float32 on the device. Measured by M4 only.
6. **Addresses as configuration.** Per-actor server address lists, local first: the handover
   point to Ray / multi-node. Parity only.

## Results

### Step 0: baseline (commit f498e46, 2026-10-24)

| config | mode | states/s | per actor | actor wait | server eval / io / idle | batch | eval/round | learner train / wait | ms/step | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|
| small | A | 48 608 | 6 076 | 44 % | 9 / 34 / 56 % | 50.0 | 0.20 ms | – | – | actor (44 %) |
| small | B | 42 582 | 5 323 | 46 % | 9 / 31 / 60 % | 50.2 | 0.20 ms | 5 % / 95 % | 6.3 | actor (46 %) |
| large | A | 28 272 | 3 534 | 63 % | 73 / 17 / 10 % | 84.2 | 4.34 ms | – | – | server (10 %) |
| large | B | 24 550 | 3 069 | 65 % | 70 / 15 / 14 % | 82.2 | 4.66 ms | 29 % / 71 % | 58.0 | server (14 %) |

Reading: with the small net *both* sides are idle, actors 44 % and servers 56 %, the signature
of the shared request queue between them (the probe's verdict "actor" is the smaller idle share;
the real limit is the bridge). With the large net the servers are the limit (73 % eval, 10 %
idle), and the two concurrent forwards cost 4.3 ms per round of 84 against 2.5 ms per round of
61 on one server (cache / core contention, as before). Full system costs 10-13 % states/s against
actors + servers alone (the learner and the replay process take cores).

### Step 1: uint8 observations on the wire (2026-10-24)

One line in `Actor.post` (`.astype(np.uint8)`); the server's `predict_batch` already converts to
float32. A 24-state request shrinks from 41 070 to 11 908 pickled bytes. Microbenchmark
(shared `mp.Queue`, messages/s): 8→1 producers 6 797 → 11 677 (+72 %), 8→2 7 571 → 9 366.

| config | mode | states/s before → after | Δ | actor wait | server eval / io / idle | batch | bottleneck |
|---|---|---|---|---|---|---|---|
| small | A | 48 608 → 54 340 | +12 % | 44 → 39 % | 9 / 34 / 56 → 11 / 35 / 54 % | 50 → 46 | actor (both sides idle) |
| small | B | 42 582 → 47 218 | +11 % | 46 → 42 % | 9 / 31 / 60 → 10 / 32 / 58 % | 50 → 47 | actor (both sides idle) |
| large | A | 28 272 → 33 888 | +20 % | 63 → 56 % | 73 / 17 / 10 → 85 / 13 / 2 % | 84 → 90 | server (2 % idle) |
| large | B | 24 550 → 31 386 | +28 % | 65 → 55 % | 70 / 15 / 14 → 85 / 12 / 2 % | 82 → 88 | server (2 % idle) |

Reading. The large net gained the most: its servers went from 10-14 % idle to 2 %, so the queue
had been starving even the eval-bound servers, and the smaller messages now keep them full
(the remaining limit is the forward pass, 85 % eval). The small net gained 11-12 % and keeps
the queue signature: actors 39-42 % and servers 54-58 % idle, and the server's io *share* did
not move, because that time is per message (queue get, lock, framing), not per byte; message
rate rose with throughput. The mean batch did not rise either, so the 64 KB pipe was not what
set it; arrival rate against the 2 ms round wait does. Both point at step 2: the cost is the
message count through one lock, which only per-pair connections remove. Learner numbers
unchanged (the budget sets its rate). Commit: see git log (step 1).

### Step 2: pair connections (2026-10-24)

`SocketTransport` in `async_az/transport.py`: the server listens at a Unix socket path, actors
connect (retrying until it is up), one connection per (actor, server), single writer and
reader each; the server multiplexes with `connection.wait` and accepts late actors inside
`take`; the actor posts to the server with the fewest of its own requests in flight; 1 MB
socket buffers. Messages still pickled. Selected with `transport="socket"` (async and sync
configs, `--transport socket` on both runners); the queue transport stays the default and the
reference. Sync-loop parity holds bit for bit on sockets with two servers.

Microbenchmark, per-pair pipes (messages/s): uint8 request 1→1 134 938, 8→1 18 487 (one
reader unpickling everything), 8→2 150 673; descriptors 8→1 159 508. Against the shared queue's
11 677 / 9 366 for 8→1 / 8→2.

| config | mode | states/s step 1 → 2 | Δ | vs baseline | actor wait | server eval / io / idle | batch | rounds/s | bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| small | A | 54 340 → 81 290 | +50 % | +67 % | 39 → 3 % | 11 / 35 / 54 → 18 / 79 / 2 % | 46 → 25 | 588 → 1 615 | server (2 % idle), actors 3 % |
| small | B | 47 218 → 71 269 | +51 % | +67 % | 42 → 4 % | 10 / 32 / 58 → 23 / 72 / 4 % | 47 → 26 | 504 → 1 391 | actor (4 %), servers 4 % |
| large | A | 33 888 → 35 872 | +6 % | +27 % | 56 → 50 % | 85 / 13 / 2 → 92 / 8 / 0 % | 90 → 88 | 188 → 205 | server (0 % idle) |
| large | B | 31 386 → 33 482 | +7 % | +36 % | 55 → 50 % | 85 / 12 / 2 → 91 / 8 / 0 % | 88 → 87 | 178 → 193 | server (0 % idle) |

Reading. The bridge is gone: on the small net the actors' wait fell from 39 % to 3 % and the
servers' idle from 54 % to 2 %, so both sides are now saturated at once, a balanced system,
and states/s rose by half (two thirds over the baseline). What the servers do with their time
is the next target: 79 % of it is `io`, i.e. per-message work (unpickling a request, pickling
a response, the wait call) at 1 600 rounds/s, and only 18 % the forward pass. The mean batch
halved (46 → 25) because requests now arrive as fast as the actors post them and the server
drains what is there each round instead of accumulating behind a lock; more, smaller rounds
is the right behaviour for latency and is why the actors stopped waiting. Step 3 (raw slot
layout, no pickling) attacks the 79 %. The large net is now purely eval-bound (0 % idle, 92 %
eval) and gained only what the queue had still been costing it (+6-7 %); it needs a faster
forward (a GPU), not a faster transport. The learner followed the budget: 740 steps in the
small window against 400.

### Requests per second and the training-side headline

`req/s` is the actors' posting rate (requests counted in `post`, differenced over the window).
`trained/s` is samples the learner consumed per second (the replay process's
`samples_consumed`, differenced; added to the probe as `trained_per_s` after step 2, the rows
below are steps × 256 / 60 from the logs). Note the budget: trained/s = replay ratio × positions
finished per second as long as the learner keeps up, so it follows *finished* positions and, over
a 60 s window with ~110 s games, lags and jitters the way pos/s does (step 1's large net shows
+28 % states/s and +0 % trained/s for that reason: the window caught a different phase of the
games). states/s is the instantaneous rate; trained/s is the figure that matters and needs
longer windows to be read precisely.

| config | mode | req/s step 0 → 1 → 2 | states per request | trained/s step 0 → 1 → 2 | learner steps in 60 s |
|---|---|---|---|---|---|
| small | A | 2 025 → 2 264 → 3 387 | 24 → 24 → 24 | – | – |
| small | B | 1 774 → 1 967 → 2 970 | 24 → 24 → 24 | 2 048 → 1 707 → 3 157 | 480 → 400 → 740 |
| large | A | 1 178 → 1 412 → 1 495 | 24 → 24 → 24 | – | – |
| large | B | 1 023 → 1 308 → 1 395 | 24 → 24 → 24 | 1 280 → 1 280 → 1 451 | 300 → 300 → 340 |

Requests carry 24 states throughout (G48 / K2), so req/s is states/s / 24 and the two tell the
same story; the rounds/s column (588 → 1 615 on the small net) is where the server's view of
message rate changed. On the small net the learner trained 54 % more samples per second after
step 2 than at the baseline; on the large net 13 %, bounded by the servers' forward pass.

### GPU servers after step 2 (Modal T4:4, 2026-10-24)

Large net, 8 actors, 2 servers on T4s, 1 learner on a third T4, socket transport, 16 vCPUs;
180 s warm-up, 60 s window; 4.3 min, ~$0.25. Against the first GPU probe (4 actors, queue
transport, 2 nccl learners) and the laptop's step 2 large B row:

| where | transport | actors | states/s | per actor | actor wait | server eval / io / idle | batch | eval/round | per state | trained/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Modal T4, first probe | queue | 4 | 9 543 | 2 390 | 24 % | 19 / 18 / 61 % | 31 | 1.25 ms | 40 µs | – |
| Modal T4, step 2 | socket | 8 | 22 687 | 2 836 | 3 % | 48 / 31 / 19 % | 28 | 1.20 ms | 43 µs | 707 |
| laptop, CPU servers, step 2 | socket | 8 | 33 482 | 4 185 | 50 % | 91 / 8 / 0 % | 87 | 4.69 ms | 54 µs | 1 451 |

Yes: the actors' wait is gone on the GPU too (24 % → 3 %), and per actor they now run at the
container's full speed (2 836 states/s; the vCPU is still ~0.7 of a laptop core). The GPU
servers have headroom: 19 % idle, and their 48 % eval is latency-bound (1.2 ms per round of 28,
43 µs per state, the same per-state cost as a batch of 61 on the laptop CPU), so a larger batch
would cost them almost nothing. The limit on this box is actor CPU, as the first probe said:
8 actors on 16 vCPUs deliver 22.7k states/s where the laptop's 8 cores deliver 33.5k, and the
T4 pair would take several times more. Two more actors per vCPU is not possible, so the GPU
case needs cheaper actors (compiled game core) or more CPU nodes (disaggregation), and on the
server side a bigger batch per round (a longer `max_wait` once actors are plentiful) and step
5's staging. One fix from this run: on Linux an actor that exits with unread responses resets
its socket instead of closing it; the server's `take` now drops the connection on either.
