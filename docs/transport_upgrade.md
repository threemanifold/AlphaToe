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

### More actors vs more servers (Modal T4:4, 2026-10-24)

Two follow-up runs on the same box and preset (large net, socket transport, 1 learner on a T4,
180 s warm-up, 60 s window). Run 3 asks the question "what do the T4 servers reach when actors
are plentiful": the container's CPU raised to Modal's cap of 40 physical cores (48 is rejected at
creation: *"CPU request out of bounds. Must be between 0.125 and 40 cores"*) and 32 actors.
Run 4 keeps 16 cores and 8 actors and adds a third GPU server, to compare with the step 2 run.

| run | cores | actors | servers | states/s | per actor | actor wait | server eval / io / idle / reload | batch | eval/round | per state | pos/s | trained/s | learner busy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| step 2 | 16 | 8 | 2 | 22 687 | 2 836 | 3 % | 48 / 31 / 19 / 2 % | 28 | 1.20 ms | 43 µs | 176 | 707 | 6 % |
| run 4 | 16 | 8 | 3 | 25 355 | 3 169 | 4 % | 37 / 28 / 31 / 3 % | 26 | 1.17 ms | 44 µs | 278 | 1 069 | 10 % |
| run 3 | 40 | 32 | 2 | 83 051 | 2 595 | 11 % | 58 / 31 / 1 / 10 % | 77 | 1.08 ms | 14 µs | 1 079 | 4 368 | 40 % |

Run 3 is the headline: four times the actors gave 3.7× the states (83k/s, 2.5× the laptop's
best) and 6× the trained samples per second (4 368/s against 707), with the two T4 servers now
at 1 % idle and the learner 40 % busy at 16.8 steps/s (23.7 ms per step of 256 on a T4). The
batch per round grew 28 → 77 at the same 1.1 ms per round, i.e. 14 µs per state: the GPU's
forward was latency-bound before and the bigger batch was nearly free, exactly as predicted.
The servers' time now splits 58 % eval, 31 % io (per-message pickling: step 3's target, unchanged
by the GPU), 10 % reloads (102 reloads in 60 s at 61 ms each: 0.84 versions/s × 2 servers; with
a faster learner `publish_every` 20 is too eager for a 4×2048 net and this becomes a real cost,
see step 6/push weights). The actors are at 11 % wait, so the box is now balanced between actor
CPU and the servers' io; the next factor comes from step 3 (cheaper messages → more eval share)
and, after that, more actor cores than one Modal container can hold (disaggregation).

Run 4 answers the "more servers" question: with the actors at 3 % wait a third server has no
work to take, so the servers' idle rose 19 → 31 % and the batch fell 28 → 26. states/s rose
12 % (per actor 2 836 → 3 169), which is within host-to-host variance between two Modal
containers and in any case cannot come from server capacity that was not used; the learner was
over 90 % idle in both runs and was never the limit. The pos/s and trained/s columns move more
(176 → 278, 707 → 1 069) than states/s does because 60 s windows catch different game phases
(129 vs 91 states per finished position); read states/s for the comparison. Rows are in
`probe.jsonl` (run 4's row was rebuilt from its snapshots: both containers appended to the same
file on the volume and the later commit won; the `note` field says so), snapshots in
`checkpoints/gpu_probe_3`, `gpu_probe_4`. Cost: about $0.35 and $0.25.

### Step 3: the slot layout as the wire format (2026-10-24)

`async_az/payload.py` (`Payload`: obs shape and dtype, action size, `max_states` = ceil(G / K);
request = 16 B header + n obs rows + n mask rows, response = header + n priors rows + n values;
`pack_*` / `unpack_*` over any buffer, views made per message) and `SlotTransport` in
`transport.py`: step 2's connections, `send_bytes` of the used prefix of one of the actor's K
slots, `recv_bytes_into` a row of the server's preallocated staging region, views handed out
(valid until the next `take`), responses packed the same way and copied out on the actor; the
payload signature is checked in the handshake. The endpoint interface became a `Protocol`
(`ActorEndpoint` / `ServerEndpoint`; the queue classes are `Queue*Endpoint`), so `serve_once`'s
type now says what it means. `transport="slots"`; `"socket"` stays as the pickled reference.
Suite 131 passed, slow learning test passed, sync parity holds on `slots`.

Microbenchmark `--mode raw` (`send_bytes` / `recv_bytes_into`, no pickle), messages/s against
step 2's pickled pipes: 11 680 B slot 1→1 163 648 (134 938), 8→1 165 121 (18 487), 8→2
143 551 (150 673); 16 B header 8→2 143 786 (159 508 for 40 B descriptors). Raw and pickled
pipes are the same within noise at 8→2: pickling 12 KB arrays was never the per-message floor,
the wake-up and the two syscalls are (~7 µs per message either way).

| config | mode | states/s step 2 → 3 | Δ | actor wait | server eval / io / idle | batch | rounds/s | trained/s |
|---|---|---|---|---|---|---|---|---|
| small | A | 81 290 → 82 654 | +2 % | 3 → 3 % | 18 / 79 / 2 → 19 / 78 / 2 % | 25 → 25 | 1 615 → 1 643 | – |
| small | B | 71 269 → 68 986 | −3 % | 4 → 3 % | 23 / 72 / 4 → 23 / 71 / 5 % | 26 → 26 | 1 391 → 1 354 | 3 157 → 3 043 |
| large | A | 35 872 → 37 476 | +4 % | 50 → 49 % | 92 / 8 / 0 → 93 / 7 / 0 % | 88 → 87 | 205 → 214 | – |
| large | B | 33 482 → 33 222 | −1 % | 50 → 50 % | 91 / 8 / 0 → 92 / 7 / 0 % | 87 → 86 | 193 → 194 | 1 451 → 1 386 |
| GPU, run 3 config | B | 83 051 → 82 613 | 0 % | 11 → 12 % | 58 / 31 / 1 → 62 / 25 / 1 % (reload 10 → 11) | 77 → 68 | 537 → 609 | 4 368 → 4 452 |

(GPU row: Modal T4:4, 40 cores, 32 actors, 2 T4 servers, 1 T4 learner, 4.3 min, ~$0.35;
`checkpoints/gpu_probe_5`.)

Reading: no change in states/s anywhere, which the microbench had already said, and a
correction to step 2's reading of the small net. Its 78 % server "io" is not per-message
work: at 1 643 rounds/s per server with 1.05 requests per round, io is 0.47 ms per round for
one receive, one concatenate and one send, far more than a message costs (7 µs); most of it is
the server blocked in `wait` for the *next* request to arrive. That wait counts as io because
`idle` is only charged to rounds where nothing arrives within `max_wait` (2 ms), and with
inter-arrivals of 0.6 ms nothing ever misses. The small net has been actor-bound since step 2
(actors 97 % work, servers starved), the large net is eval-bound (93 %), and the GPU box is
actor-bound too (actors 88 % work, 2 580 states/s each against the 2 836 of the 8-actor run);
the GPU servers show their new headroom as smaller batches (77 → 68) at more rounds (537 →
609) and io 31 → 25 %, not as states/s. The step is kept because it is the layout steps 4
and 5 need and it removes the server's per-message allocation (which matters once the staging
region is pinned and feeds the device directly), not because it bought throughput.

Two consequences for the plan (the first done in the next section). (1) The server's `io` section must be split into `wait`
(blocked for the first request of a round) and `io` (receive, batch assembly, reply) before
step 4 is measured, or the shared-memory carrier will be judged against a number that is
mostly arrival latency. (2) No current configuration is bound by the server's per-message
cost, so step 4 cannot show in states/s on any of them; it is measured for the server's io
proper and for its effect on round latency (actor wait), and goes in only if that moves. The
levers for throughput are elsewhere: actor CPU (the compiled game core), the servers' reloads
on the GPU box (11 % at `publish_every` 20), and the latency hiding of K.

### The server's io was mostly starvation: accounting fixed (2026-10-24)

Sanity check first, `max_wait` 2 ms → 0.1 ms on small A (slots): states/s, eval and batch
unchanged, idle 2 → 19 %, io 78 → 61 %. The direction confirmed the theory but the size did
not, and the reason is mechanical: `connection.wait` is a poll selector with a timeout in whole
milliseconds, so 0.1 ms became 1 ms and most blocked waits still fit inside a non-empty round.
A setting cannot measure this; the server has to time it. Each server endpoint's `take` now
records the seconds it was blocked before the first request (`waited`), and the server books
that under `idle` whether or not a request arrived (an empty take is additionally counted,
`empty`); `io` is the per-message work only. Idle and the former "wait" were the same
physical state, blocked with nothing to do, so they are one section; the split is
independent of `max_wait`. Probe prints `empty takes/s` next to `rounds/s`.

| run | eval | io | idle (blocked) | empty takes/s | rounds/s | states/s |
|---|---|---|---|---|---|---|
| small A, old accounting | 19 % | 78 % | 2 % | – | 1 643 | 82 654 |
| small A, new accounting | 19 % | 10 % | 70 % | 10 | 1 609 | 81 023 |
| GPU run 5 (T4:4, 40 cores, 32 actors), old | 62 % | 25 % | 1 % | – | 609 | 82 613 |
| GPU run 6, same config, new | 63 % | 16 % | 10 % | 3 | 609 | 82 481 |

Locally the small net's servers do 0.06 ms of per-message work per round and are blocked 70 %
of the time: 29 % utilised, a ceiling near 5 000 rounds/s each, the actors are the limit by a
wide margin (the earlier inference of 0.26 ms per round from the sanity run was wrong, for the
poll-granularity reason above). On the GPU box the queue is not always non-empty either: run
5's 25 % io was 16 % per-message work plus 9 % blocked, so step 3's cut of the GPU servers' io
was 31 → 16 % in real work, and the servers are 10 % starved there too (arrivals come in
bursts as actors alternate their two groups). Everything else reproduced within noise (batch
67.8 both, rounds/s 609 both, states/s −0.2 %). The per-round server overhead that a profile
would attack is 0.06 ms locally and 0.26 ms for 2.8 requests on a container vCPU; the profile
is postponed. Rows in `probe.jsonl` (run 6 tagged in `note`), snapshots in
`checkpoints/gpu_probe_6`; the run 6 snapshots still carry the blocked time under `t_wait`
(the section was merged into idle right after), the probe sums it into idle.

### Step 5: pinned staging on the GPU server (2026-10-24)

Decision after the accounting fix: the shared-memory carrier (step 4) is deferred. It would
save the socket copies of ~20 KB per request, a fraction of the 16 % server io on the GPU box
and none of the message count, and it does not interact with GPU staging: with either carrier
the batch has to be gathered from many actors' slots into one contiguous buffer. It stays in
the design as the negotiated per-connection carrier (header says the slot, server reads it in
place if it can attach the actor's region, inline otherwise), to be built when a colocated GPU
node is actor-rich enough to make the servers' per-message cost the limit.

Step 5 as built: `forward_masked(x, mask)` on the nets is the tensor-level inference and
`predict_batch` its numpy wrapper (CPU path unchanged, bit for bit); `serve_once` takes a
`gather` callable; on a CUDA device the inference server owns a `Staging`: pinned uint8/bool
input buffers the round is gathered into, one non-blocking upload each, the float32 cast on
the device, outputs copied non-blocking into pinned float32 buffers and one stream sync, with
responses packed from views of those. Removes the host-side uint8 → float32 conversion (4× the
bytes on the bus) and one of the two synchronisations. Grows on demand; `pin=False` runs the
same path on pageable memory for the CPU tests. The loop shape is unchanged: pipelining
(upload round i+1 while round i computes) is reserved for later and is what these buffers and
the single sync point are for. `analysis/async_az/gpu_check.py` is the CUDA equivalence check
and microbench for a GPU container (pytest is not in the image): staging == `predict_batch`
to 1e-6, and 1.24 → 1.04 ms per gather + eval of 65 states on a T4 (4×2048 net) in isolation.

| run (T4:4, 40 cores, 32 actors, 2 T4 servers, slots) | eval/round | batch | rounds/s | server eval / io / idle / reload | actor wait | states/s | trained/s |
|---|---|---|---|---|---|---|---|
| run 6, before | 1.03 ms | 67.8 | 609 | 63 / 16 / 10 / 11 % | 11 % | 82 481 | 3 974 |
| run 7, pinned staging | 0.84 ms | 61.5 | 696 | 59 / 20 / 11 / 10 % | 10 % | 85 474 | 4 146 |

Reading: the round's eval cost fell 18 % (1.03 → 0.84 ms at a slightly smaller batch; per state
15.2 → 13.7 µs), the servers answer more rounds per second (609 → 696) with smaller batches,
and states/s rose 3.6 % because the box is actor-bound (actors 90 % work, 10 % wait) and the
faster round only shortens their wait a little. The servers' io share rose 16 → 20 % with the
round count (per round it is unchanged, 0.27 ms), which is now the largest non-eval cost on
the GPU box and what pipelining would take off the critical path. ~$0.35 + $0.03 for the check.

## Where an actor's time goes (profile, 2026-10-24)

Every configuration measured so far is actor-bound, so the next lever is the actor's own
per-state cost. `analysis/async_az/actor_profile.py` runs one actor in-process (G48 K2, 100
sims, Ultimate) against an endpoint that answers inline with the small net, so no transport
and no other process is in the picture. Laptop (M4 Pro), 30 s each:

| run | states/s | µs per state |
|---|---|---|
| unprofiled | 12 786 | 78 (of which inline eval ≈ 4) |
| under cProfile | 6 564 | profiler roughly doubles small calls |

Profiled shares (cumulative, 197k states): `encode` 50 %, `_expand` 31 % (`next_state` 27 %,
1.59 M calls = 8.1 children per leaf), `_select_child` 6 %, inline eval 5 %, everything else
(backup, generators, absorb, stats) 8 %. Unprofiled per-call microbench on 880 mid-game states:
`encode` 30.8 µs, `next_state` 2.9 µs, expanding all children 19.2 µs (incl. `Node`), `legal_mask`
1.6 µs, `is_terminal` 0.7 µs, `_select_child` (9 children) 0.8 µs, a 3-level generator round trip
0.06 µs, `np.stack` of a 24-state batch 0.2 µs per state. The cProfile shares are inflated for
the two functions made of thousands of tiny calls (`encode` calls `action_to_rc` 81+ times, `kron`
twice; `next_state` does `divmod`, two tuple copies and a generator-based `winner`), so the honest
split is roughly encode 40 %, expand 25 %, select+backup 5 %, eval 5 %, the rest interpreter
overhead spread over the loop.

Two findings before any compiled core: (1) `encode` builds the 9×9 planes through 81 Python
calls and two `np.kron`; a precomputed index map does the same in numpy in 9.0 µs (bit-identical
on the 880 states), i.e. ~22 µs of the 78 are avoidable in pure numpy; (2) expansion creates all
8 child states eagerly and the search visits a small fraction of them (100 sims, ~840 states built
per move); creating a child's state on its first selection would cut most of the 19 µs. Both are
Python changes with bit-for-bit parity; together they bring the actor to ~35 µs per state (~2×).
A compiled core attacks what remains (rules, tree and encode in machine code, ~1–3 µs per state)
and is what makes one core able to feed a GPU server.

### Actor step 1 as built: index-map encode + lazy child states (2026-10-24)

`UltimateTicTacToe.encode` gathers the five planes through two precomputed maps (global cell →
action, cell → local board): no per-cell Python, no `kron`; 30 → 8 µs, bit-identical to the loop
version (which lives on in `tests/test_games.py` as the reference). `MCTS._expand` now records a
prior per legal move but builds a child's state only when the search first descends into it
(`MCTS.child`, used by `_simulate`, both self-play loops and `MCTSAgent`); children keep their
`legal_actions` order so noise, `choose` and `root_info` are unchanged. Counted over ten games:
752 states built per ply before, 93 visited, so 7 of 8 `next_state` calls are gone.
`tests/test_search_regression.py` replays five seeded games (frozen before the change, with a
state-seeded evaluator) and checks every observation, mask and visit distribution bit for bit;
the slow learning test passed. Single actor in-process: 12 786 → 30 831 states/s.

| config (laptop, slots, 8 actors × 2 servers) | before | after |
|---|---|---|
| small A (2×256) states/s | 82 654 (actors 3 % idle, servers 70 % blocked) | **173 460** (actors 6 % idle, servers 42 % idle, eval 39 %) |
| large A (4×2048) states/s | 37 476 (eval-bound, actors 49 % idle) | 38 609 (eval-bound, actors 76 % idle) |
| small B states/s, pos/s, trained/s | 68 986, 767, 3 043 | **159 206, 1 744, 6 982** |

Reading: 2.1× on the actor-bound configs, which stay actor-bound (the two CPU servers now spend
39 % in eval); the eval-bound large config is unchanged, as it must be, and its actors are now
three quarters idle, so the same actors could feed about twice the server capacity. Per actor
this is ~22k states/s on a laptop core; the remaining 45 µs per state are the search loop's
interpreter overhead, the leaf's own `next_state` + `legal_actions` (×3) + encode (~13 µs) and
the response absorb; that is what a compiled core would take.

| run (T4:4, 40 cores, 32 actors, 2 T4 servers, 1 learner, large preset, slots) | states/s | trained/s | batch | rounds/s | eval/round | server eval / io / idle / reload | actor wait | bottleneck |
|---|---|---|---|---|---|---|---|---|
| run 7, before the actor changes | 85 474 | 4 146 | 61.5 | 696 | 0.84 ms | 59 / 20 / 11 / 10 % | 10 % | actors |
| run 8, index-map encode + lazy children | **156 722** | 6 322 | 236.6 | 331 | 1.69 ms | 56 / 24 / 4 / 16 % | 30 % | servers (4 % idle) |

GPU run 8 (2026-10-24, ~$0.30, snapshots in `checkpoints/gpu_probe_8`): the box flipped from
actor-bound to server-bound. The 32 actors post 6 530 requests/s (1.83× run 7), the servers
answer in rounds of 237 states (3.8× larger) at 331 rounds/s, and states/s rose 1.83× to 157k
with the actors now waiting 30 % of the time. Per state the T4 round is 7.1 µs (1.69 ms / 237),
down from 13.7 µs, because the bigger batch amortises the per-round cost; eval is 56 % of the
server's life, io 24 % (0.73 ms per round, up from 0.27 ms with the 3.8× larger gather), and
reloads 16 % (148 in the window, the same `publish_every` cadence but each reload now costs a
larger share of a busier server). The learner is at 54 % train (6 322 trained/s) and the
realized ratio stays 4.0, so the trainer is not the limit either. Levers from here, in order of
expected value: the reload cost (16 %: reload less often or swap weights on the device without
rebuilding), pipelining the gather/upload with the forward pass (io 24 %), and a third server
(the actors, 30 % idle, can feed it: this is run 4's question asked again with the servers now
the binding side).

| run (T4:4, 40 cores, 32 actors, 1 learner, large preset, slots) | servers | states/s | trained/s | batch | rounds/s | eval/round | server eval / io / idle / reload | reloads (window) | actor wait | trainer train | realized ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| run 8 | 2 | 156 722 | 6 322 | 236.6 | 331 | 1.69 ms | 56 / 24 / 4 / 16 % | 148 | 30 % | 54 % | 4.00 |
| run 9 | 3 | 167 644 | 8 116 | 116.2 | 481 | 1.09 ms | 52 / 22 / 6 / 19 % | 288 | 25 % | 73 % | 3.86 |

GPU run 9 (2026-10-24, ~$0.30, `checkpoints/gpu_probe_9`): a third T4 server buys 7 % more
states/s, not 50 %. The three servers are still the binding side (6 % idle) but less of their
time is eval: the rounds are half the size (237 → 116 states), so the T4 needs 9.4 µs per state
instead of 7.1 (the 4×2048 net amortises its per-round cost worse at the smaller batch), and
reloads take 19 % (288 in the window: the publish cadence is tied to learner steps, the learner
now runs 32 steps/s, every server reloads 1.6 times per second at ~120 ms each). The actors
still wait 25 %: that is queueing behind the other actors' rounds, not starvation. Meanwhile
the single T4 learner is at 73 % train and the realized ratio slipped to 3.86 (< 4.0): at ~8.2k
samples/s it is about to become the limit, so a fourth GPU would have to go to a second learner,
not a fourth server. Order of levers unchanged: reload cost first (19 % of three servers), then
pipelining the gather (22 %), then learner throughput (DDP on two GPUs, or a bigger local batch).

**Champion configuration rerun** (laptop, `champion_config_local_B_actor1.log`; 3×512 net,
400 sims, batch 512, ratio 15, 10 actors, 2 CPU servers): 69 107 → 122 682 states/s, i.e. the
steady rate at ~384 states per position goes from ~180 to ~320 positions/s, now server-bound
(servers 10 % idle, io 35 %). The sync runs that made the champion produced 88 pos/s (uttt_9,
32 Modal cores) and 158 pos/s (uttt_10, this laptop, 14 workers); their 6.59 M positions took
14.3 h, which the async system would do in ~5.7 h on this laptop at the same net, simulations
and ratio. The learner is 15 % busy at ratio 15. (The probe's own pos/s, 234, lags: 400-sim
games outlast the 60 s window.)

| run (T4:4, 40 cores, 32 actors, 3 T4 servers, 1 T4 learner, large preset, slots) | G×K | states/s | trained/s | req/s | batch | rounds/s | eval/round | server eval / io / idle / reload | actor wait | trainer train | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| run 9 | 48×2 | 167 644 | 8 116 | 6 985 | 116.2 | 481 | 1.09 ms | 52 / 22 / 6 / 19 % | 25 % | 73 % | 3.86 |
| run 10 | 96×2 | 175 976 | 8 057 | 3 666 | 125.0 | 469 | 1.14 ms | 53 / 16 / 10 / 20 % | 19 % | 70 % | 4.21 |

GPU run 10 (2026-10-24, ~$0.30, `checkpoints/gpu_probe_10`): doubling G halved the request
rate (each request now carries 48 states) but the batch barely moved, 116 → 125, because the
states arriving per server per round did not move either: 58.7k states/s × 2.13 ms. States/s
+5 %, io per state down (16 %: half the messages), and *both* sides are now partly idle at the
same time, servers 10 % and actors 19 %, with the trainer at 70 %. That is the signature of a
latency stall, not of a capacity limit, and the reloads are the candidate: 282 per window on
three servers at ~120 ms each means a server is unavailable 20 % of its time in 120 ms chunks,
every request that lands in one waits up to 120 ms, two groups of 48 states (~7 ms of actor
work each) cannot hide that, and while those actors are stuck the other two servers see fewer
arrivals too. The publish cadence is `publish_every` = 20 learner steps at 31.6 steps/s, i.e.
1.6 reloads/s per server, a cadence chosen when the learner was ten times slower. Next
experiment, one change: `publish_every` 100 (a reload every ~3 s, still a fraction of the
sampled age), expecting the reload share to drop to ~4 % and the stall with it; after that,
a cheaper reload (weights handed over without re-reading a file) if the share still matters.

| run (T4:4, 40 cores, 32 actors G96 K2, 3 T4 servers, 1 T4 learner, large preset) | publish every | states/s | trained/s | batch | rounds/s | server eval / io / idle / reload | reloads | actor wait | trainer train, ms/step | ratio | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|---|
| run 10 | 20 steps | 175 976 | 8 057 | 125.0 | 469 | 53 / 16 / 10 / 20 % | 282 | 19 % | 70 %, 22.1 | 4.21 | server |
| run 11 | 100 steps | **208 818** | 7 016 | 114.1 | 611 | 66 / 18 / 12 / 3 % | 48 | 5 % | 35 %, 13.1 | 4.00 | actor (5 % idle) |

GPU run 11 (2026-10-24, ~$0.30, `checkpoints/gpu_probe_11`): the reload stall was the
diagnosis and it held. One change, `publish_every` 20 → 100: reload share 20 → 3 %, actor wait
19 → 5 %, states/s +19 % to 209k, and the box is actor-bound again (actors 95 % busy, servers
12 % idle at 66 % eval). The batch *fell* slightly, 125 → 114, as the user predicted and
against my "flat to slightly up": the reload bursts (a 120 ms pile-up released into one big
round) were lifting the mean, and without them the round period dropped from 2.13 to 1.64 ms,
more than the 19 % rise in arrivals. The learner also got faster per step, 22.1 → 13.1 ms: the
publish (checkpoint write) was costing it ~9 ms per step amortised at every 20 steps; at ratio
4.00 it is now budget-bound at 35 % busy with 7.0k trained/s (less than run 10's 8.1k because
run 10's 4.21 ratio was the learner catching up on a backlog, not a sustainable rate).
Sampled age 28 (vs 114 in run 10). Standing: with reloads all three servers stopped at the
same instant (they poll the same version); the agreed follow-ups are a reload lock (at most one
server reloads at a time, the actors' fewest-in-flight routing keeps them busy on the others)
and, as the real fix, a background reload into a second device copy swapped between rounds.
The next wall is the actors: 32 of them on 40 cores at 95 %, ~6.5k states/s each on a
container vCPU, i.e. the compiled game core or more cores.

## Long local run `async_uttt_2` (2026-10-24 22:50 → 2026-10-25 09:49): beats the champion

`scripts/train_async.py --run async_uttt_2` on the laptop, champion hyperparameters (3×512,
400 sims, batch 512, lr 1e-3, ratio 15, window 24 000 games, temperature 6 moves), 10 actors
G48 K2, 2 CPU servers, 1 learner, publish every 100 steps, checkpoint every 180 versions, no
resume. Stopped by hand after 12.0 h at version 4503; the result files are in
`analysis/async_az/results/async_uttt_2/` (arena rows, head-to-head, config, every 10th
metrics row), the weights in the gitignored `checkpoints/async_uttt_2/`.

| | this run | champion uttt_10 (sync) |
|---|---|---|
| wall time | 12.0 h | 14.3 h |
| positions generated | 15.4 M (293k games) | 6.6 M |
| learner samples | 231 M (ratio 15.1 realized) | ratio 15 |
| pos/s | 380 → 350 (longer games) | 158 |
| states/s | 125k → 116k | – |
| idle: actor / server / trainer | 16 / 9 / 80 % (server-bound) | – |
| sampled age (versions) | 187 once the window filled | window 30 iterations |
| losses at the end | policy 1.33 (still falling), value 0.34 (flat since hour 6) | – |

Hourly arena (`analysis/async_az/arena_watch.py`, 50 games, 400 sims vs rollout MCTS, seed =
version): −0.86 (v0), 0.06 (v406), 0.54 (v819), 0.78 (v1230), 0.88 (v1638), 0.82, 0.80,
0.92 (v2856), 0.98 (v3257, 7.5 h) → budget doubled to 3200 sims: 0.76 (v3655), 0.80 (v4072).
The champion's it200 scores 0.96 vs 1600 sims. Head-to-head v4464 vs uttt_10 it200, 100
games, 400 sims each, 6 temperature moves: **W 46 D 33 L 21, score 0.62 (SE 0.05)**, i.e. a
clear win after 83 % of the champion's wall time on the same laptop.

Operational findings: (1) every published version is kept in `params/` (3 MB each, 1.2 GB/h)
and the 0.8 GB buffer checkpoint on top; with the downloaded GPU-probe weights (~87 GB) the
disk reached 3.3 GiB free and the run would have died within two hours: pruning (keep the
measured versions and the last few) belongs to the run itself. (2) stdout under nohup is
block-buffered; `metrics.json` is the live record. (3) The watcher's subprocess costs two
cores for ~4.5 min per hour and is otherwise invisible to the run. Decided next: async resume,
the arena as part of the run (with a reference checkpoint for head-to-head) plus pruning and
flushed logs, then one cheap Modal stop-and-resume dry run; speed work and multi-node after.

## Graceful stop and resume (2026-10-25, commits 37e5337 and 0ba8bca)

SIGTERM / SIGINT to the driver now end a run like `max_time` does: the learners finish the
cycle, publish, write the checkpoint, the driver closes its children and dumps the snapshots
(a repeat within a second is a duplicate, `uv run` forwards signals; a later repeat is the
hard stop; the children ignore SIGINT so a terminal Ctrl-C reaches only the driver).
`--resume` continues a run from `checkpoint/`: the store is truncated to just below the
checkpoint version and the learner republishes it, every rank loads model and optimizer, the
replay process loads the window, its sampling RNG and the controller counters, the driver keeps
the metrics rows up to the checkpoint and continues the elapsed time. A used directory without
`--resume` / `--fresh` is refused. Dry run on a copy of `async_uttt_2` (checkpoint v4500 with
the 1.25 M-position window, store at v4503): versions 4501-4503 were dropped and replaced,
the first cycle came 58 s after launch (loading the 832 MB window plus process start), losses,
sampled age (~190), buffer size and the sample counters continued without a step, SIGTERM
after two cycles left a checkpoint at v4503 with `resumes` = 1, no process left behind.

## Arena and pruning as a child of the run (2026-10-25)

`async_az/arena.py` replaces the standalone watcher. One child process of the driver (also
runnable alone on a finished directory: `python -m async_az.arena --run NAME [--once]`) polls
`params/latest` and, when due (`every_seconds` since the last measurement or `every_versions`
since the last measured version, whichever first; 0 disables a trigger), plays the newest
version against rollout MCTS (budget doubles after two saturated scores; replayed from the
rows on resume), head-to-head against a reference checkpoint (`--arena-reference`, e.g. the
previous champion) and against itself: the newest *measured* version at least `--arena-self-gap`
older, always on disk. One row per (version, opponent) in `arena.jsonl` with `kind`
mcts/reference/self and score = (W − L) / games. Matches run in subprocesses of the existing
scripts (now with `--out`), in their own process group so a stop takes the pool workers along;
the arena never touches the inference servers (decided: CPU child for now; later either a
separate machine per measurement or an arena actor with pinned servers for nets that need
batched inference, the seam being the two `play_*` functions). The same child prunes
`params/` after every poll: measured versions, every `--keep-every`-th and the last
`--keep-last` stay; `checkpoint/` is never touched. Smoke run through the launcher (ultimate,
champion config, 150 s, arena every 3 versions with 4 games at 50 sims, reference uttt_10
it200, self-gap 3, keep every 5 / last 3): v0 measured vs mcts and reference, v7 vs all three
(self vs v0), params left {0, 5, 7, 10, 11, 12}, a match in progress at the close was ended
with its workers. Six arena tests; suite 156 passed.

## Modal GPU dry run of resume + arena (2026-10-25, `gpu_resume_1`, T4:4 + 40 cores, ~9 min, ~$0.65)

Two launches of `scripts.train_async` through `infra/modal_app.py --gpu` (`checkpoints/` root on
the volume via `AZ_OUT_DIR`; learner cuda:0, 3 servers cuda:1-3; arena every 4 versions, 10
games at 100 sims vs 200-sim MCTS, vs uttt_10 it200 on the volume, self-gap 4; keep every 2nd
+ last 3). Segment 1 (32 actors G96, 240 s): the first finished games appeared only after
~200 s, so one version. Not slow: every actor ran 7.5k states/s from t = 20 s (235k states/s
box-wide), but G games started together advance together, and at 400 sims a game is ~20k
states, so the time to the first game is G x 20k / 7.5k s. Segment 2 (`--resume`, G48,
max-time 520): resumed from v1 at 241 s elapsed, versions 2-3 at once from the owed budget,
v4 after the ~110 s refill, then a version every ~3 s (33 steps/s, 170-190k states/s, learner
~80 % idle), final checkpoint v29 with `resumes` = 1, arena rows for v4 and v27 (self: v27 beats
v4 9-1-0; reference: 0-10 against the champion at 100 sims, as expected this early), params
pruned to {even, 27, 28, 29}, clean exit and volume commit. One 60 s cycle (v27 -> v28) with
the learner 97 % idle: the actors' game cohorts (all 32 actors restarted at the resume) finish
in waves, so positions arrive in bursts until the cohorts desynchronise; a startup transient,
seen in the laptop run too. Follow-ups: staggered game-slot starts in the actor (shorter
time-to-first-game, no cohort waves, less work lost per resume); a `--report-every` flag (5 s
snapshots are too coarse for 3 s cycles: the per-cycle probe is noisy); `ckpt_every` must be
set for the box's version cadence (3 s here).

## RunPod via SkyPilot, steps 1-2 (2026-10-25)

`skypilot[runpod]` 0.14.1 and the `runpod` SDK are in the `infra` extra; the key from `.env` is
stored with `runpod config` (`~/.runpod/config.toml`), `sky check runpod` passes. Storage: a
RunPod *network volume* (Secure Cloud only, one datacenter, attached at pod creation, mounts at
`/workspace`, $0.07/GB-month) created by SkyPilot from `infra/sky/volume.yaml` (`az-vol`, 50 GiB,
EU-RO-1; `infra: runpod/<country>/<datacenter>`), mounted by a task's `volumes:`; our code
needs only `AZ_OUT_DIR=/workspace`. SkyPilot's RunPod backend cannot stop pods (tear down only;
the volume keeps the state) and has no multi-node. Hello world (`infra/sky/hello.yaml`, L4,
~10 min incl. checks, ~$0.10): launch to job done ~4 min; the pod is a container on a
48-thread EPYC 9254 host with a cgroup quota of 5.1 CPUs (`RUNPOD_CPU_COUNT` 6, 62 GB RAM),
`nproc` reports 1 and `os.cpu_count()` 48, so actor counts must come from the quota, not from
either; a Python loop runs at ~60 % of the laptop's per-thread speed (3.10 vs 3.12 image);
host CPU pressure ~15 %. GPU stock of the cheap cards (A5000, 3090, L4) was LOW everywhere at
the time; the REST catalog `GET api.runpod.io/v2/catalog/datacenters?include=GPU_AVAILABILITY`
lists stock per datacenter. Next: the task YAML for the launcher (step 3) and a short 1-GPU
run with resume (step 4).

## RunPod via SkyPilot, steps 3-4: the launcher on a pod, resume on the volume (2026-10-25)

`infra/sky/train_async.yaml` (workdir sync with `.skyignore`, `uv sync` with the cache on the
volume, `AZ_OUT_DIR=/workspace`, `RUN`/`ARGS` task envs). Run `rp_test_1` on one L4 pod
(6-vCPU quota, $0.59/h, ~20 min pod time ≈ $0.20): segment 1 `sky launch` with 4 actors G16,
one server and the learner sharing the GPU, publish every 20 steps, arena every 5 versions
(6 games at 100 sims vs 200-sim MCTS, uttt_10 it200 from the volume, self-gap 5), keep every
5th + last 3; segment 2 `sky exec --resume` on the same pod. First launch to run start ~8 min,
nearly all the first `uv sync` writing 5.7 GB of torch + CUDA libraries to the network volume;
the resume launch started within a minute from the cache. Results pulled with
`infra/sky/vol.sh sync`: 97 contiguous metrics rows, resumed at v47 (332 s elapsed; v46 ended
at 302 s, ~30 s refill with G16), counters and losses continuous, final checkpoint v97 with
`resumes` 1, 40 arena rows over 14 versions (mcts / reference / self), params pruned exactly
to the rule (31 files, all measured versions kept). Throughput on this box: ~40k states/s and
~145 pos/s from 4 actors, server-bound with batches of ~18 (one server sharing the L4 with the
learner, 4 actors x 2 groups x 8 states: round overhead dominates at this size); actors ~23 %
wait. A test box, not a throughput box. Pod torn down, API lists no pods.

## Ray step 1: install and primitive baseline (2026-10-26, branch `ray-runtime`)

Plan in `ray_plan.md`. Ray 2.59.0 as the optional extra `ray` (`uv sync --extra ray`); no
module outside `analysis/async_az/ray_bench.py` imports it. First surprise: a driver started
by `uv run` makes Ray 2.59 start its workers through `uv run` as well (the
`RAY_ENABLE_UV_RUN_RUNTIME_ENV` hook, on by default); on this laptop those workers die with
`No module named 'ray'` (also with `--directory`), and the first actor call hangs forever.
With the hook off (the env var set to 0 before `import ray`) the workers run the venv's own
interpreter: `ray.init` 7.6 s, first actor call 0.08 s, shutdown 1.5 s. Every Ray entry point
of ours sets that variable.

The bench (14-core M4 Pro, 24-state uint8 request of 11.9 KB; `transport_bench.py` numbers in
brackets): actor call 170 us sequential and 44 us pipelined (22.7k calls/s);
`ray.wait(timeout=0)` 2 us; the request as a direct actor call with a response-sized answer
306 us round trip, 5.9k requests/s with 2 in flight and 9.1k with 8; object store put + get
219 us for the request, 918 us for 4 MB; `ray.util.queue.Queue` on one shared queue 2.2k
msgs/s with one producer [mp queue 84k], flat at 1.9k with 4 or 8 producers [8k], 2.7k with
8 producers and 2 consumers [pipes 140-160k]. The queue is one actor on one thread, so adding
producers only stretches their puts (0.5 ms alone, 3.3 ms at 8). Consequences: the Ray queue
transport (step 3) will cap the whole system near 1k requests/s, about 25k states/s, i.e.
below one laptop actor's demand; the flag and board reads at 170 us justify the cached events
(poll at most every 0.1 s); liveness checks are free; and direct actor calls are the measured
5-8x better link for the optimisation discussion after step 7.

## Ray steps 2-4: seams, primitives, the Ray runtime (2026-10-26 to 2026-10-29)

Step 2 put three seams into the multiprocessing path with no behaviour change (the sync
bit-for-bit test is the acceptance): the learner <-> replay pipe behind `channel.py` (a
learner leaves by a close marker, EOF stays the crash fallback, and a send to a learner that
left is `Closed`, never an error: the hard stop used to end with a `BrokenPipeError` in the
replay process, a hole as old as the pipe), the store's shared memory behind a `Board`, and
`make_runtime` choosing the runtime from `AsyncConfig.runtime`. Step 3 added the Ray flavour of
each primitive (`ray_primitives.py`): queue, flags actor with cached events, board actor with a
cached version read (refresh every 0.1 s), two-queue channel with a polled `wait_any` (1 ms
tick), the `queue` transport over Ray queues with the endpoints unchanged. Step 4 is the Ray
runtime (`ray_runtime.py`): the roles' entry functions run verbatim inside `Role` actors, one
CPU each, GPU shares from the device map; the driver loop did not change. Driver tests
(training, resume) run on both runtimes; a run owns the Ray session unless one existed.

First comparison, a preview of step 7 (laptop, tictactoe, mlp 64x2, 25 sims, 4 actors G16 K2,
1 server, 1 learner, ratio 2.0, 25 s each, means over the published versions):

| runtime | versions | states/s | games/s | actor idle | server idle | trainer idle | bottleneck |
|---|---|---|---|---|---|---|---|
| mp (queue) | 104 | 19000 | 186 | 10 % | 6 % | 83 % | trainer |
| ray (queue) | 3 | 5454 | 50 | 79 % | 7 % | 97 % | server |

3.5x slower, and exactly the shared-queue ceiling of step 1: 8 states per request puts 5.4k
states/s at ~680 requests/s, each a put and a get of ~0.5 ms on the one queue actor, booked
as server time (the server is "busy" waiting on `take`). The actors sit at 79 % idle waiting
for answers; the learner, throttled by the replay ratio, publishes 3 versions instead of 104.
Expected and accepted for "make it work"; the optimisation candidates stay those of step 1
(direct actor calls, or the existing `socket` transport, which is address-based already).

## Othello speed check (2026-10-30, laptop M4 Pro, commit 15c0495 + probe/actor_profile arch flags)

Actors (actor_profile, tiny MLP answered inline, 100 sims): Ultimate 30.7k, othello6 38.8k, othello
31.8k states/s per core: Othello's Python rules cost what Ultimate's do. Profile (8x8): move
generation + flips ~25%, encode ~13%, the rest is the tree (select / expand / nodes); no hot spot.

Forward pass per position (one thread on CPU vs MPS), batch 1 / 128:

| net | CPU | MPS |
|---|---|---|
| Ultimate MLP 3x512 | 60 / 2.5 us | 227 / 3.1 us |
| othello6 resnet 4x64 rms | 438 / 135 us | 530 / 5.7 us |
| othello6 resnet 6x64 rms | 965 / 198 us | 665 / 8.1 us |
| othello resnet 6x64 rms | 1167 / 692 us | 668 / 13.2 us |
| othello resnet 10x128 rms | 3579 / 3629 us | 943 / 55 us |

The CPU runs 3x3 convs at ~50 GMAC/s per core (28M MACs in 561 us for the 12 tower convs of
6x64 on 8x8) where the MLP's matrix multiplies reach ~335 GMAC/s: per operation the conv is ~7x
less efficient here, so a CPU server cannot feed even one actor. The norm adds ~13% on CPU
(rms 680, layer 672, batch 615, none 601 us/pos); channels_last changes nothing.

Full system (probe, slots transport, 100 sims, 40 s window; rows in results/probe.jsonl):

| config | states/s | pos/s | bottleneck | server batch, eval/state |
|---|---|---|---|---|
| othello6 4x64, A4 G48, CPU server + CPU learner | 6.4k | 156 | server (actors wait 95%) | 96, 154 us |
| othello6 4x64, A4 G48, MPS server + MPS learner | 39.5k | 475 | server | 91, 23 us |
| othello6 4x64, A6 G96, 1 MPS server | 82.4k | 1099 | server | 264, 11 us |
| othello6 4x64, A6 G96, 2 MPS servers (one GPU) | 87.4k | 1240 | server | 114, 21 us |
| othello 6x64, A6 G96, 1 MPS server | 52.3k | 871 | server | 263, 18 us |

MPS works as a server and learner device as is (generic predict path; the CUDA staging is
skipped). Server-bound everywhere; a second server process on the same GPU adds 6%. Open: the
8x8 run trained at a realized ratio of 1.2 (target 4) while its learner reported 76% wait.

## Ray step 7: the two runtimes measured (2026-10-30, laptop, `analysis/async_az/runtime_compare.py`)

Same configuration on both runtimes, 4 actors G16 K2, 1 server, 1 learner, ratio 2.0, probe
gauges averaged over the published versions after the first two. `small`: tictactoe, mlp
64x2, 25 sims, 45 s per run. `large`: othello6, resnet 4x64, 60 sims, 120 s per run. Rows in
`analysis/async_az/results/runtime_compare.jsonl`.

| config | runtime | versions | states/s | requests/s | actor idle | server idle | server io | trainer idle | bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| small | mp | 198 | 79946 | 9993 | 46 % | 26 % | 36 % | 83 % | trainer |
| small | ray | 9 | 5437 | 680 | 80 % | 7 % | 90 % | 97 % | server |
| large | mp | 7 | 4909 | 614 | 96 % | 1 % | 2 % | 70 % | server |
| large | ray | 4 | 2736 | 342 | 89 % | 4 % | 49 % | 94 % | server |

Reading it per link. The request path is the whole story: on Ray the server spends 90 %
(small) and 49 % (large) of its time in `take` and `reply`, i.e. in puts and gets on the one
queue actor, against 36 % and 2 % for the multiprocessing queue; that is ~1.4 ms of queue
work per request (two to three operations at ~0.5 ms), independent of the model. On the small
net the link is everything: 680 requests/s, the ceiling the step 1 bench predicted, 15x fewer
states than mp, and the learner (97 % idle) starves for data. On the large net the compute
per round is ~1.5 ms on this CPU and the gap shrinks to 1.8x; on a GPU with a real model a
round is tens of milliseconds and the same 1.4 ms becomes a small share, which is the case
the plan is built for. The other links do not register: ms per replay batch is equal on both
runtimes (0.4-0.5 ms: the sampling itself), the learner <-> replay channel and the reports
queue are invisible at one message per batch and per second, and the flag and board reads are
cached. Ray's own overhead outside the links: init ~8 s, shutdown ~2 s, and the first version
arrives a few seconds later than on mp (actor start-up through the raylet).

Consequences for the link decision (after step 9, as planned): the fix is the request path
only, and the candidates in order are the existing `socket` transport unchanged (per-pair TCP,
address-based, cross-node already; the runtime hands the actors the servers' addresses), direct
actor calls (the bench's 6-9k requests/s per server, but the server becomes an actor method),
and one Ray queue per server (scales the ceiling with the servers, same code). Note on the
step 4 preview: its Ray figure reproduced (5454 then, 5437 now); its mp figure (19k) was low
against today's 80k at the same version rate (4.2 vs 4.4 versions/s), so that run was likely
on a loaded machine; today's rows are the reference.

### Ray step 8, part 1: Ray inside a Modal container (CPU pre-check, 2026-10-30)

Question: does the Ray runtime start and run inside a Modal container (gVisor sandbox, CPU
quota, container `/dev/shm`), and does the volume resume work through it, before any GPU is
rented? Changes first, all local: `scripts/train_async.py --runtime {mp,ray}`; the Modal images
install the `ray` extra; a local `ray.init` is told the container's CPU quota (`AZ_WORKERS`:
Ray would otherwise see the host's cores, 24 here against a quota of 8) and a 256 MB object
store; and the runtime refuses to start when the roles need more CPU slots than Ray offers
(each role holds one for its lifetime; short of slots Ray would wait forever, which is how a
2-core container would have failed: silently).

Run: tictactoe MLP 2x64, 25 sims, 3 actors G16 K2, 1 server, 1 learner, arena every 30 s,
`MODAL_CPU=8 MODAL_MEM_GB=8`, CPU image. Fresh run 90 s then `--resume` 60 s, two launches.

| launch | wall | result |
|---|---|---|
| fresh (image rebuild included, 37 + 53 s) | 1.7 min | v13 at 93 s, arena at v0 and v4, checkpoint on the volume, exit 0 |
| resume | 1.2 min | "resumed from v13 (step 260, 93s)", v14..v18 to 155 s, exit 0 |

Findings: Ray starts and runs under gVisor with nothing special; the container's `/dev/shm`
is the host's (192 and 455 GB on the two hosts), so the object-store concern does not apply on
Modal (the small store setting stays: it costs nothing and covers Docker-style 64 MB hosts);
`os.cpu_count()` is the host's 24 against the 8-core quota, so passing `AZ_WORKERS` to
`ray.init` matters. Throughput (1.3-1.9k states/s on 3 actors) is not the point of this run
and the Ray queue ceiling applies as on the laptop. Cost: a few cents (8 cores, ~3 min, two
starts). Part 2 is the GPU box (on approval): the same launcher with `--learner-devices` /
`--server-devices` on T4s, where Ray sets the CUDA mask per role.

### Ray step 8, part 2: the GPU box (Modal T4:2, 2026-10-30)

Same launcher, `--runtime ray --learner-devices cuda:0 --server-devices cuda:1`, 16 vCPUs,
othello6 resnet 4x64, 60 sims, 8 actors G16 K2, 1 server, 1 learner, batch 256, ratio 2,
publish every 50, arena every 60 s (2 workers). Fresh 240 s, then `--resume` 240 s. About
$0.30 for the two launches (4.3 and 4.2 min of container time each).

| launch | result |
|---|---|
| fresh | both T4s placed by Ray (learner and server each see `cuda`), v1 at 248 s, arena at v0, checkpoint on the volume, exit 0 |
| resume | "resumed from v1 (step 50, 248s)", v2 at 488 s, exit 0 |

Parity holds: the Ray runtime runs, places on GPUs, checkpoints and resumes on the volume
through the unchanged launcher, nothing special for the container. The run is `ray_gpu_1` on
the volume; the probe gauges (cumulative over the 229 s of the fresh run) say the rest:

| | value |
|---|---|
| states/s, total / per actor | 1 820 / 228 |
| actor time waiting for the server | 90 % |
| server eval / io / idle | 6 / 89 / 3 % |
| requests per round / states per round | 16 / 127 |
| eval per round (T4) / per state | 4.4 ms / 34 µs |
| queue work per request (server side) | 3.9 ms (laptop: 1.4 ms) |
| replay time in (non-blocking) ingest gets | 50 % |
| positions/s generated, versions | 26.6, one per ~240 s at batch 256 x ratio 2 |

Two readings. First, the per-operation cost of the Ray queue is ~4x the laptop's on this box
(~2 ms per put or get against ~0.5 ms): Modal's sandbox makes every remote call dear, and the
replay service shows the same thing from the other side, half its time in empty
`get(block=False)` calls, each a round trip to the queue actor (free on a multiprocessing
queue). Second, the plan's assumption "a GPU round is tens of milliseconds, so the link's
milliseconds are a small share" does not hold for a net of this size on a T4: the round is
4.4 ms, the queue work for its 16 requests is ~62 ms, so the box is link-bound by a wide
margin: the server evaluates 6 % of the time, the actors wait 90 %. The October 24 socket
run on the same box class (8 actors, 16 vCPUs, T4 servers, a different preset and game, so a
loose comparison) made 22 687 states/s with the actors waiting 3 %: a 12x gap, where the
laptop's large-net gap was 1.8x. Versions were also rare by my own choice (batch 256 x
ratio 2 = 6 400 positions per publish; the laptop comparison used batch 64), which is why
each launch shows one version; it does not change the per-link reading.

Consequence: the link decision should not wait for step 9. A multi-node measurement over a
link that caps a T4 server at ~230 requests/s would measure the link, not the cluster.
Candidates unchanged, in order: the existing `socket` transport (address-based, no Ray on the
request path; the runtime hands the actors the servers' addresses), direct actor calls, one
Ray queue per server (scales the ceiling, not the per-call cost). Side note from this run:
PyTorch warns once per process that Ray's deserialised arrays are read-only
(`replay_buffer.py:202`, `inference.py:69`); nothing writes into those tensors, so it is
noise, to be copied or silenced when the request path changes anyway.

### Link decision implemented: slots under Ray (laptop, 2026-10-30)

The Ray runtime now honours `transport` like the mp runtime: `socket` / `slots` are the
existing per-pair connections at `host:port` addresses picked on the servers' nodes
(`Role.address`, asked of each server's actor before it starts; the endpoints are plain data
until first use, so they pickle into the actors and the actors connect once the servers
listen); `queue` stays as the Ray-queue transport. No transport code changed: the factory
takes the addresses. `analysis/async_az/runtime_compare.py --transports slots`, 45 s per run,
4 actors, 1 server, 1 learner, same configurations as step 7:

| config | runtime | transport | versions | states/s | requests/s | actor idle | server idle | server io | trainer idle | ms/step | bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small | mp | slots | 292 | 111 961 | 13 995 | 26 % | 8 % | 46 % | 79 % | 0.6 | trainer |
| small | ray | slots | 117 | 76 043 | 9 505 | 23 % | 14 % | 44 % | 77 % | 1.6 | replay |
| small | ray | queue (step 7) | 9 | 5 437 | 680 | 88 % | 0 % | 90 % | 97 % | – | server |
| large | mp | slots | 3 | 5 278 | 660 | 96 % | 0 % | 2 % | 84 % | 60.4 | server |
| large | ray | slots | 3 | 5 326 | 666 | 94 % | 1 % | 3 % | 88 % | 42.1 | server |
| large | ray | queue (step 7) | 4 | 2 736 | 342 | 89 % | 4 % | 49 % | 94 % | – | server |

Reading. On the large net the two runtimes are now the same system: 5.3k states/s both, the
server 2-3 % in io on both, i.e. the request path costs nothing measurable under Ray once it
is a socket; the step 7 gap (1.8x) is gone. On the small net Ray reaches 68 % of mp (76k
against 112k, from 5.4k with the Ray queue, 14x better) and the remaining gap is a different
link: the learner's step is 1.6 ms against 0.6 ms and the bottleneck reads "replay", i.e. the
learner <-> replay channel, which is still a Ray channel (a queue-actor put and get per
batch, ~1 ms) and shows against a 0.6 ms step on a 2x64 MLP. On any real net (60 ms steps on
the large config here, tens of ms on a GPU) that millisecond per batch is invisible, so it
stays as it is; if it ever matters, the same socket treatment applies to that channel. The
full suite passes with the Ray rows of the driver test extended to `socket` and `slots`
(213 passed), and the Ray primitives test runs the socket transport with the actors as Ray
tasks at a `host:port` address. Next: the same T4:2 launch as step 8 part 2 with
`--transport slots`, to put the figure next to the 1.8k states/s of the Ray queue and the
22.7k of the October 24 socket run (on approval).

### Link decision confirmed on the GPU box (Modal T4:2, 2026-10-30)

Same launch as step 8 part 2 (`ray_gpu_1`) with `--transport slots`: othello6 resnet 4x64,
60 sims, 8 actors G16 K2, 1 server on cuda:1, 1 learner on cuda:0, 16 vCPUs, 240 s, ~$0.15.
Run `ray_gpu_2` on the volume. Cumulative gauges over the 228 s of the run; the Ray-queue
run and the October 24 socket run (different game and preset, two T4 servers) beside it:

| | ray + slots | ray + queue (`ray_gpu_1`) | mp + socket, Oct 24 |
|---|---|---|---|
| states/s, total / per actor | 22 300 / 2 716 | 1 820 / 228 | 22 687 / 2 836 |
| versions in 240 s (batch 256 x ratio 2) | 16 | 1 | – |
| actor time waiting for the server | 67 % | 90 % | 3 % |
| server eval / io / idle | 73 / 21 / 3 % | 6 / 89 / 3 % | 48 / 31 / 19 % |
| rounds/s, states per round | 357, 61 | 14, 127 | – , 28 |
| eval per round / per state (T4) | 2.0 ms / 33 µs | 4.4 ms / 34 µs | 1.2 ms / 43 µs |
| server io per request | 76 µs | 3.9 ms | – |
| arena | v0 -1.00, v5 +1.00, v12 +1.00 (saturated, budget doubled) | v0 only | – |

Reading. The request path is fixed: 76 µs of server io per request against 3.9 ms, 50x, and
the box runs 12x more states with the same roles, images and launcher, the only difference
being that the actors talk to the server over TCP connections Ray knows nothing about. The
system is now where the mp runtime was on this box class: per actor the same 2.7-2.8k
states/s, and the one T4 server is the limit (73 % evaluating, 3 % idle, the actors waiting
67 % of their time for it; the October run had two servers and its actors did not wait). The
remaining Ray links behave as on the laptop: the learner is data-bound by the ratio (800
steps = exactly 2 x the 102 853 positions generated), the replay service still spends half its
time in empty non-blocking gets on the Ray ingest queue (not binding: 4 s of sampling in
228 s), reports and flags are invisible. Next for throughput on a box like this would be a
second GPU server or the server-side work (CUDA graphs, bf16) that is in progress on the mp
side; both are orthogonal to the runtime. Step 9 (multi-node) can proceed on this link: the
addresses are node IPs already.

### Ray step 9, part 1: two nodes on GCP (2026-10-30)

The user's GCP project (`gradient-483819`, europe-west4) instead of Nebius for the first
multi-node run, as a debugging ground. Quota there: T4 and L4 one each on demand, two each
preemptible, A100 one preemptible; `SSD_TOTAL_GB` 500 (SkyPilot's default 256 GB disk x 2
nodes exceeded it: `disk_size: 100`). SkyPilot's nodes are identical, so the cluster is two
spot n1-highmem-8 + T4 (`infra/sky/gcp_two_t4.yaml`), about $0.5/h: node 0 is the stateful
node (Ray head with 5 CPU slots and a `stateful` resource; driver, learner + server sharing
its T4, replay, arena), node 1 offers its 8 vCPUs and gets the 8 actors. Nothing on node 1
touches files, so the run directory stays on node 0's disk and no shared storage is needed
for this layout (it becomes necessary when servers or the arena spread across nodes).

Three lessons from the first launches, all in the task file now: SkyPilot's job runner sets
`OMP_NUM_THREADS=1`, which `nproc` honours (the worker offered 1 CPU slot; the runtime's slot
check refused to start with 13 roles on 6 slots instead of hanging: `getconf _NPROCESSORS_ONLN`);
`ray stop` on the head also stops SkyPilot's own Ray on that node and leaves the cluster in
INIT (`sky start` recovers it; ours now runs under its own `--temp-dir` and is stopped by
killing those processes only); the launcher's exit code must be carried out of the run section.

Run `gcp_1`: othello6 resnet 4x64, 60 sims, 8 actors G16 K2, 1 server, 1 learner, batch 256,
ratio 2, slots transport across the two nodes, 240 s:

| | GCP two nodes, ray + slots | Modal T4:2 one box, ray + slots |
|---|---|---|
| states/s, total / per actor | 15 000-17 500 / ~2 000 | 22 300 / 2 716 |
| versions in 240 s | 12 | 16 |
| actor time waiting | 68 % | 67 % |
| server eval / io / idle | 80 / 14 / 3 % | 73 / 21 / 3 % |
| server eval per round (T4) | 3.2 ms (shared with the learner) | 2.0 ms |
| server io per request | 70 µs (TCP across nodes) | 76 µs (loopback) |

The multi-node link costs nothing visible: 70 µs of server io per request over the network
against 76 µs on one box; the box is server-bound as before, with the T4 slower per round
because the learner shares it, and the n1 vCPUs slower per actor than Modal's. The cluster
came down with no instances left.

Follow-up the same evening: the two-node run's learner did not learn (value loss flat at
0.95 for 12 versions), and neither did the same configuration single-node on the GCP head
with the mp runtime, nor on the laptop, while the Modal run of the afternoon and the user's
`oth6_1` had learned. Bisecting by commit on the laptop GPU with `oth6_1`'s configuration
(200 sims, alpha 1, 8 temperature moves, ratio 4): 8d16351 learned 3 of 3 times (value loss
0.76 -> 0.56 in 240 s), every later commit stayed flat 7 of 7 times, and reverting every
functional line of the GPU-server commit did not restore it. The published nets told the
story: identical at v0, but by v35 the flat runs' value head had its first ReLU 100 % dead
(constant value output) and the policy head's ReLU 83 % dead, against no dead units in the
learning runs: a dead-ReLU collapse after the un-normalised 1x1 head convolutions, on a
knife edge that the runtime, the node layout and the transport had nothing to do with. The
user found the same in an independent run; the fix is 780ffff (no ReLU after the head's 1x1
convs, value output starting at zero). With it, on the laptop GPU: the 60-sim GCP
configuration 0.94 -> 0.62 by step 750, the 200-sim configuration 1.00 -> 0.56 by step 1500.
The multi-node figures above (throughput, link cost) are unaffected; a re-run with the fix is
not needed for step 9's question.

### Ray step 9, part 2: four CPU nodes, the run directory on a bucket (GCP, 2026-10-30/31)

`infra/sky/gcp_cpu_cluster.yaml`: four on-demand n2-standard-8 (preemptible CPU quota is 0),
the bucket `gs://gradient-483819-az-runs` mounted on every node at the run directory
(SkyPilot `MOUNT_CACHED`: local write cache, background upload). Node 0: Ray head with 4 CPU
slots + `stateful` (driver, learner, replay, arena); nodes 1-3: 8 slots each + `worker`; the
two servers pinned to `worker` with the new `--server-node` (so they reload weights across
nodes through the bucket), 20 actors in the remaining slots. Small config (tictactoe MLP 2x64,
25 sims, G16 K2, batch 64, ratio 2, publish every 20), 240 s. Three launches, two problems:

1. **Livelock on the ingest queue** (`cpu_1`, no version in 15 min). Stack dumps: the actors
   blocked in `ingest_queue.put` (queue full), the replay in `ingest_queue.get(block=False)`,
   the learner waiting for its first batch. The replay's drain loop ran until the queue was
   empty, and with 20 actors refilling a remote Ray queue whose every `get` is a ~1-2 ms round
   trip, it never was: the learners were never served. Fix 294a450: the drain is bounded
   (`INGEST_BATCH` 256 games per pass), production beyond the ingest rate throttles the actors
   on `put`, which is the right back-pressure. Side findings: the driver does not enforce
   `max_time` while no cycle completes (a stalled run lives until cancelled), and a file the
   cached mount is still writing is not on the bucket (snapshots appeared only at the end).
2. **Servers crashed on a published file not yet visible on their node** (`cpu_2`: v1 was
   published, both servers died with `FileNotFoundError` on `v000001.pt`, the driver aborted
   with the exit code propagated). The board (a Ray actor) announces a version the instant the
   learner writes it on node 0; the cached mount delivers the file to node 3 seconds later.
   Fix 99036a5: `maybe_reload` treats a missing file as "not here yet" (counted as
   `not_visible`) and keeps serving the current version; the file is loaded on a later round.

`cpu_3` with both fixes, 240 s: 20 versions, exit 0, every artefact on the bucket (params,
checkpoint directory, metrics, snapshots, arena):

| | value |
|---|---|
| states/s, total / per actor | ~47 000-53 000 / ~2 400 |
| actor time waiting for the servers | 13-18 % |
| servers (2, CPU, node 3) eval / io / idle | 45 / 29 / 12 % each, ~1 000 rounds/s |
| reloads per server / rounds served a version behind the board | 19 / 103 000 of 242 000 (43 % of the time) |
| bucket delay per version, from the above | ~5 s |
| learner steps in 238 s / time waiting for batches | 400 / 94 % |
| replay time in ingest / positions ingested / samples served | 98 % / 742 000 / 25 600 |
| samples owed to the learner at the end | 1.46 M |

Reading. The network and the storage both work: actors on three nodes drive servers on a
fourth at 50k states/s with little waiting, and the weights, checkpoint and logs flow through
the bucket. The costs are now visible and both sit on Ray queues: the servers served stale
weights 43 % of the time because the bucket takes ~5 s to deliver a 28 kB file (a version
every 12 s here; harmless with slower publishing, and the figure to beat for any push-based
weight distribution), and the learner was starved: 400 steps in four minutes against a budget
of 1.46 M samples, because the replay spent 98 % of its time ingesting 742k positions one
record per cross-node round trip and served a batch between drains. The ingest link, invisible
on one box, is the bottleneck of the scattered layout. Next lever, not done: fetch batches from
the Ray ingest queue in one round trip (`get_nowait_batch`), or carry the ingest over the same
socket transport as the requests. Cost of the three launches: about $1.60 for an hour of four
nodes.
