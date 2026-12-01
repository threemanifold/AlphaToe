"""Advanced 3: a miniature self-play training system (everything together).

THE PATTERN
-----------
The shape of the real async AlphaZero runtime, shrunk until it fits on a screen:

    SelfPlay x N ──games──> Queue ──> Replay ──samples──> Learner
         ^                                                   │
         └──────── weights (Board: version + ObjectRef) <────┘
    Flags: stop_actors, stop_replay, stop_learner     Driver: start, watch, evaluate, stop

- The "network" is a value table for tic-tac-toe, V[board] = expected result for X, learned
  by Monte Carlo averaging. Self-play picks moves greedily on V (with some exploration).
  It is crude, but it gets visibly better than a random player within seconds.
- Every role is an actor with a long `run()` method (lesson 7). The driver keeps the run
  refs and polls them with `ray.wait(timeout=0)`: a finished run before stop = a crash.
- Self-play actors are *threaded* (max_concurrency=2, lesson 5) so the driver can call
  `stats()` while `run()` loops. Replay is an *async* actor: its intake loop awaits the
  queue while `sample()` calls from the learner are served in between.
- Weights travel through the object store; the board holds only the version and a ref
  (lesson 8). Self-play polls the version cheaply and fetches weights only when it changes.
- Placement by resources (lesson 6): the learner asks for half of a (logical) GPU, every
  self-play actor for one CPU.
- Shutdown order matters: producers first (so nobody blocks on a full queue), then replay,
  then the learner. Then wait with a timeout, then kill.
"""

import random
import time
from collections import deque

import ray
from _common import check, run
from ray.util.queue import Empty, Full, Queue

# --------------------------------------------------------------------------- the game

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for i, j, k in LINES:
        if b[i] and b[i] == b[j] == b[k]:
            return b[i]
    return 0


def place(b, move, player):
    return b[:move] + (player,) + b[move + 1 :]


def choose(b, player, V, eps, rng):
    moves = [i for i in range(9) if b[i] == 0]
    if V is None or rng.random() < eps:
        return rng.choice(moves)
    # X (+1) maximizes V, O (-1) minimizes it; random tie-break.
    return max(moves, key=lambda m: (player * V.get(place(b, m, player), 0.0), rng.random()))


def play_game(V, eps, rng, agents=(1, -1)):
    """Plays one game. Players not in `agents` move at random. Returns (states, result)."""
    b, player, states = (0,) * 9, 1, []
    while True:
        b = place(b, choose(b, player, V if player in agents else None, eps, rng), player)
        states.append(b)
        w = winner(b)
        if w or 0 not in b:
            return states, w
        player = -player


@ray.remote
def evaluate(V, games=400, seed=0):
    """Greedy agent vs a random player, half the games as X and half as O."""
    rng = random.Random(seed)
    score = {"win": 0, "draw": 0, "loss": 0}
    for g in range(games):
        me = 1 if g % 2 == 0 else -1
        _, w = play_game(V, 0.0, rng, agents=(me,))
        score["draw" if w == 0 else "win" if w == me else "loss"] += 1
    return {k: v / games for k, v in score.items()}


# --------------------------------------------------------------------------- shared roles


class FlagReader:
    """Cached read of one flag: at most one remote call per `every` seconds."""

    def __init__(self, flags, name, every=0.1):
        self.flags, self.name, self.every = flags, name, every
        self.last, self.value = 0.0, False

    def __call__(self):
        if not self.value and time.monotonic() - self.last > self.every:
            self.value = ray.get(self.flags.is_set.remote(self.name))
            self.last = time.monotonic()
        return self.value


@ray.remote(num_cpus=0)
class Flags:
    def __init__(self):
        self.flags = set()

    def set(self, name):
        self.flags.add(name)

    def is_set(self, name):
        return name in self.flags


@ray.remote(num_cpus=0)
class Board:
    def __init__(self):
        self.version, self.ref = 0, None

    def publish(self, version, boxed_ref):
        self.version, self.ref = version, boxed_ref[0]

    def version_now(self):
        return self.version

    def latest(self):
        return self.version, [self.ref]


# --------------------------------------------------------------------------- roles


@ray.remote(num_cpus=1, max_concurrency=2)
class SelfPlay:
    def __init__(self, board, queue, seed, eps=0.2):
        self.board, self.queue, self.eps = board, queue, eps
        self.rng = random.Random(seed)
        self.games, self.version = 0, 0

    def run(self, flags):
        stop = FlagReader(flags, "stop_actors")
        V, last_poll = None, 0.0
        while not stop():
            if time.monotonic() - last_poll > 0.2:
                last_poll = time.monotonic()
                if ray.get(self.board.version_now.remote()) != self.version:
                    self.version, [ref] = ray.get(self.board.latest.remote())
                    V = ray.get(ref)
            states, result = play_game(V, self.eps, self.rng)
            try:
                self.queue.put([(s, result) for s in states], timeout=0.5)
                self.games += 1
            except Full:
                pass  # replay is behind; drop the game and re-check the stop flag
        return self.games

    def stats(self):
        return {"games": self.games, "version": self.version}


@ray.remote(num_cpus=1)
class Replay:
    def __init__(self, capacity, seed=0):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)
        self.received = 0

    async def run(self, queue, flags):
        # FlagReader would call ray.get, which blocks this actor's event loop (and with it
        # every sample() call). In an async actor, await the ref instead.
        last_check = 0.0
        while True:
            if time.monotonic() - last_check > 0.1:
                if await flags.is_set.remote("stop_replay"):
                    return self.received
                last_check = time.monotonic()
            try:
                game = await queue.get_async(timeout=0.1)
            except Empty:
                continue
            self.buffer.extend(game)
            self.received += 1

    async def sample(self, k):
        if len(self.buffer) < k:
            return []
        return self.rng.sample(self.buffer, k)

    async def stats(self):
        return {"games_received": self.received, "positions": len(self.buffer)}


@ray.remote(num_cpus=1, num_gpus=0.5, max_concurrency=2)
class Learner:
    def __init__(self, board, replay, lr=0.1, batch=256, publish_every=20):
        self.board, self.replay = board, replay
        self.lr, self.batch, self.publish_every = lr, batch, publish_every
        self.V, self.steps, self.version = {}, 0, 0

    def run(self, flags):
        stop = FlagReader(flags, "stop_learner")
        while not stop():
            batch = ray.get(self.replay.sample.remote(self.batch))
            if not batch:
                time.sleep(0.05)
                continue
            for s, z in batch:
                v = self.V.get(s, 0.0)
                self.V[s] = v + self.lr * (z - v)
            self.steps += 1
            if self.steps % self.publish_every == 0:
                self.version += 1
                ray.get(self.board.publish.remote(self.version, [ray.put(dict(self.V))]))
        return self.steps

    def stats(self):
        return {"steps": self.steps, "version": self.version, "gpu": ray.get_gpu_ids()}


# --------------------------------------------------------------------------- driver


class Pipeline:
    def __init__(self, n_selfplay=4):
        self.flags, self.board = Flags.remote(), Board.remote()
        self.queue = Queue(maxsize=200)
        self.replay = Replay.remote(capacity=50_000)
        self.learner = Learner.remote(self.board, self.replay)
        self.selfplay = [SelfPlay.remote(self.board, self.queue, seed) for seed in range(n_selfplay)]
        self.runs = {}  # name -> (actor, run ref)

    def start(self):
        self.runs["replay"] = (self.replay, self.replay.run.remote(self.queue, self.flags))
        self.runs["learner"] = (self.learner, self.learner.run.remote(self.flags))
        for i, sp in enumerate(self.selfplay):
            self.runs[f"selfplay{i}"] = (sp, sp.run.remote(self.flags))

    def check_liveness(self):
        """Any run() that finished before we asked it to stop has crashed: raise its error."""
        for name, (_, ref) in self.runs.items():
            if ray.wait([ref], timeout=0)[0]:
                ray.get(ref)  # re-raises the role's exception
                raise RuntimeError(f"{name} returned before being told to stop")

    def report(self, t0):
        sp = ray.get([s.stats.remote() for s in self.selfplay])
        rp, ln = ray.get([self.replay.stats.remote(), self.learner.stats.remote()])
        version, [ref] = ray.get(self.board.latest.remote())
        score = ray.get(evaluate.remote(ref)) if ref is not None else None
        games = sum(s["games"] for s in sp)
        print(f"  t={time.perf_counter() - t0:4.1f}s  games {games:6d}  "
              f"replay {rp['positions']:6d}  learner step {ln['steps']:5d}  v{version:<3d} "
              f"vs random: {score}")
        return score

    def stop(self, timeout=5):
        for flag, names in [
            ("stop_actors", [n for n in self.runs if n.startswith("selfplay")]),
            ("stop_replay", ["replay"]),
            ("stop_learner", ["learner"]),
        ]:
            ray.get(self.flags.set.remote(flag))
            refs = [self.runs[n][1] for n in names]
            ray.wait(refs, num_returns=len(refs), timeout=timeout)
        results = {}
        for name, (actor, ref) in self.runs.items():
            ready, _ = ray.wait([ref], timeout=0)
            results[name] = ray.get(ref) if ready else "still running (killed)"
            ray.kill(actor)
        self.queue.shutdown()
        return results


# --------------------------------------------------------------------------- examples


def example_1_train():
    """Run the whole system for ~12 s, report every 2 s, stop cleanly."""
    print("  untrained greedy agent vs random:", ray.get(evaluate.remote({})))
    p = Pipeline(n_selfplay=4)
    p.start()
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < 12:
            time.sleep(2)
            p.check_liveness()
            p.report(t0)
    finally:
        print("  run() results:", p.stop())


# --------------------------------------------------------------------------- extensions


def ex_1_supervise_selfplay():
    """Restart a self-play actor that died, instead of aborting the whole run."""
    raise NotImplementedError

    class SupervisedPipeline(Pipeline):
        restarts = 0

        def check_liveness(self):
            for name, (actor, ref) in list(self.runs.items()):
                if not name.startswith("selfplay") or not ray.wait([ref], timeout=0)[0]:
                    continue
                ...  # create a fresh SelfPlay, swap it into self.selfplay and self.runs,
                #      start its run(), count the restart
            super().check_liveness()  # anything else that died still aborts

    p = SupervisedPipeline(n_selfplay=3)
    p.start()
    time.sleep(2)
    ray.kill(p.selfplay[1])  # simulate losing a machine
    time.sleep(0.5)
    p.check_liveness()
    games_before = sum(s["games"] for s in ray.get([s.stats.remote() for s in p.selfplay]))
    time.sleep(2)
    p.check_liveness()
    games_after = sum(s["games"] for s in ray.get([s.stats.remote() for s in p.selfplay]))
    p.stop()

    check(p.restarts == 1, f"expected 1 restart, got {p.restarts}")
    check(games_after > games_before, "self-play did not continue after the restart")


def ex_2_scale_up_while_running():
    """Add self-play actors to a running pipeline (elastic scaling)."""
    raise NotImplementedError

    class ElasticPipeline(Pipeline):
        def add_selfplay(self, n):
            for _ in range(n):
                ...  # new SelfPlay with a fresh seed, append it, start its run()

    p = ElasticPipeline(n_selfplay=1)
    p.start()
    time.sleep(1.5)
    p.add_selfplay(3)
    time.sleep(2)
    p.check_liveness()
    stats = ray.get([s.stats.remote() for s in p.selfplay])
    results = p.stop()

    check(len(stats) == 4 and all(s["games"] > 0 for s in stats), f"stats: {stats}")
    check(all(isinstance(v, int) for v in results.values()), f"unclean stop: {results}")


EXAMPLES = [example_1_train]
EXERCISES = [ex_1_supervise_selfplay, ex_2_scale_up_while_running]

if __name__ == "__main__":
    ray.init(num_cpus=10, num_gpus=1)  # one logical GPU; the learner takes half of it
    run(EXAMPLES, EXERCISES)
    ray.shutdown()
