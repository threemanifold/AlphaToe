# Ray mini-course

Runnable lessons. Each file opens with a short explanation of one concept, then runs a few
examples of it, then has exercises with blanks for you to fill. Conceptual background for
our use of Ray is in `docs/ray_primer.md`; this folder is the hands-on part.

## Running

```bash
uv sync --extra ray                                  # once
.venv/bin/python playground/ray_examples/01_tasks.py # examples, then exercises
```

Flags, same for every file: `--examples`, `--exercises`, `--only ex_2` (substring match).

**About `uv run`:** Ray detects that it was started by `uv run` and gives every worker
process its own copy of the project environment, built on the fly. That is useful on a real
cluster, but locally it means a slow first start, and it refuses to run if the current
directory doesn't contain `pyproject.toml`. To use `uv run` anyway:

```bash
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --extra ray python playground/ray_examples/01_tasks.py
```

## Exercises

Each exercise starts with `raise NotImplementedError`. Delete that line and replace every
`...`. The checks at the bottom of the exercise tell you whether it worked. The summary at
the end of a run shows `[ok]`, `[todo]` or `[fail]` for each exercise.

## Contents

Fundamentals:

| file | concept | what you practise |
|---|---|---|
| `01_tasks.py` | `@ray.remote` functions, `ObjectRef`, `ray.get` | parallel map, `num_returns`, `.options` |
| `02_objects.py` | object store, `ray.put`, refs as arguments | sharing weights, DAGs of tasks, zero-copy numpy |
| `03_wait_and_cancel.py` | `ray.wait`, timeouts, `ray.cancel`, generator tasks | first-wins, bounded in-flight, deadlines, streaming |
| `04_actors.py` | stateful actors, handles, named actors | replay buffer, actor-to-actor calls, actor pools |
| `05_actor_concurrency.py` | async actors, threaded actors, `ActorPool` | non-blocking I/O, locks, barriers |
| `06_resources.py` | CPU/GPU/custom resources, placement groups | fractional GPUs, pinning roles, gangs of learners |
| `07_failures.py` | app errors vs system failures, retries, restarts | retrying, per-item fallback, durable state, supervisors |
| `08_coordination.py` | Ray `Queue`, flag actors, board actors | pipelines, staged shutdown, versioned weights |

Putting it together:

| file | what it shows |
|---|---|
| `10_parameter_server.py` | sync and async data-parallel SGD; pull-model workers, backup workers |
| `11_batched_inference.py` | an async server that batches requests from many clients; why the per-call cost shapes the protocol |
| `12_mini_alphazero.py` | self-play actors, queue, replay, learner, weights board, flags, liveness, staged stop; learns tic-tac-toe in seconds |
| `13_latency_benchmark.py` | call, queue and transfer costs on this machine (step 1 of `docs/ray_plan.md`) |

Suggested order: 01 to 08 in sequence, then 13 (the numbers explain a lot of what 11 and
12 do), then 10, 11, 12.

## Notes

- `ray.init(num_gpus=...)` on a machine without CUDA declares *logical* GPUs: scheduling
  behaves exactly as on a GPU box, which is all lessons 6 and 12 need.
- Lesson 7 prints `(raylet) A worker died...` lines: those are the crashes it causes on
  purpose.
- Want a UI? Changing the extra to `ray[default]>=2.59.0` adds the dashboard (http://127.0.0.1:8265)
  with the timeline of tasks and actors.
