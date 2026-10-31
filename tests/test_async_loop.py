"""Step 5: controller in the replay process, server lag guard, snapshots, the async driver."""
import json
import multiprocessing as mp
import time

import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.async_loop import AsyncConfig, train_async
from async_az.channel import channel_pair
from async_az.controller import ControllerConfig
from async_az.inference import InferenceServer
from async_az.params import ParameterStore
from async_az.replay_buffer import ReplayClient, run_replay_process
from async_az.selfplay import GameRecord, selfplay_game
from async_az.stats import Reporter, Snapshot, StatsLog
from async_az.tracking import TrackingConfig, read_jsonl
from async_az.transport import LocalTransport, wait_until
from games import make_game


def _records(game, net, seeds, version=3):
    out = []
    for i, seed in enumerate(seeds):
        gen = selfplay_game(game, n_simulations=10, seed=seed)
        req = next(gen)
        try:
            while True:
                p, v = net.predict(game.encode(req), game.legal_mask(req))
                req = gen.send((p, v, version))
        except StopIteration as done:
            rec: GameRecord = done.value
            rec.index = i
            out.append(rec)
    return out


def _setup():
    g = make_game("tictactoe")
    torch.manual_seed(0)
    return g, make_net(g, "mlp", 16, 1)


def _service(ctx, n_learners, controller, reports=None):
    ingest = ctx.Queue()
    pipes = [channel_pair(ctx) for _ in range(n_learners)]
    proc = ctx.Process(target=run_replay_process,
                       args=("tictactoe", 50, True, 0, ingest, [b for _, b in pipes], False),
                       kwargs=dict(controller=controller, report_queue=reports, report_every=0.1))
    proc.start()
    return ingest, [ReplayClient(a) for a, _ in pipes], proc


def test_budget_holds_a_sample_request_until_games_arrive():
    g, net = _setup()
    ctx = mp.get_context("spawn")
    ctl = ControllerConfig(replay_ratio=2.0, batch_size=8, min_positions=1)
    ingest, (client,), proc = _service(ctx, 1, ctl)
    try:
        client.request(8)
        assert not client.channel.poll(0.5)                 # nothing generated: nothing owed
        recs = _records(g, net, seeds=[1, 2])            # ~10-18 positions -> owed 2x that
        for r in recs:
            ingest.put(r)
        assert client.channel.poll(5)
        obs, *_ = client.receive()
        assert obs.shape[0] == 8
        n_pos = sum(len(r.samples) for r in recs)
        info = client.published(4)
        assert info["positions_generated"] == n_pos and info["samples_consumed"] == 8
        assert info["samples_owed"] == 2.0 * n_pos - 8 and info["trainer_version"] == 4
        # drain the budget: more requests than owed -> the last one waits
        k = int(info["samples_owed"] // 8)
        for _ in range(k + 1):
            client.request(8)
        for _ in range(k):
            client.receive()
        assert not client.channel.poll(0.3) and client.pending == 1
        ingest.put(_records(g, net, seeds=[3])[0])
        assert client.channel.poll(5)
        client.receive()
    finally:
        client.stop()
        proc.join(10)
    assert proc.exitcode == 0


def test_two_learners_are_granted_in_rounds():
    g, net = _setup()
    ctx = mp.get_context("spawn")
    ctl = ControllerConfig(replay_ratio=100.0, batch_size=4, min_positions=1)   # budget never binds
    ingest, (a, b), proc = _service(ctx, 2, ctl)
    try:
        for r in _records(g, net, seeds=[1, 2]):
            ingest.put(r)
        assert wait_until(lambda: a.info()["games"] == 2, timeout=10)
        a.request(4)
        assert not a.channel.poll(0.5)                      # b has no request yet: no round
        b.request(4)
        assert a.channel.poll(5) and b.channel.poll(5)
        a.receive(); b.receive()
        assert a.published(1)["samples_consumed"] == 8
    finally:
        a.stop(); b.stop()
        proc.join(10)
    assert proc.exitcode == 0


def test_owed_cap_brakes_ingest():
    g, net = _setup()
    ctx = mp.get_context("spawn")
    ctl = ControllerConfig(replay_ratio=10.0, batch_size=4, min_positions=1, max_owed_batches=2)
    ingest, (client,), proc = _service(ctx, 1, ctl)
    try:
        recs = _records(g, net, seeds=[1, 2, 3, 4])
        ingest.put(recs[0])                              # owed = 10 x positions > 8: brake engages
        assert wait_until(lambda: client.info()["generation_blocked"], timeout=10)
        for r in recs[1:]:
            ingest.put(r)
        time.sleep(0.5)
        assert client.info()["games"] == 1               # the others wait on the ingest queue
        while client.info()["generation_blocked"]:       # consume until the brake releases
            client.sample(4)
        assert wait_until(lambda: client.info()["games"] == 4, timeout=10)
    finally:
        client.stop()
        proc.join(10)
    assert proc.exitcode == 0


def test_server_lag_guard_refuses_until_reloaded(tmp_path):
    g, net = _setup()
    ctx = mp.get_context("spawn")
    store = ParameterStore(tmp_path / "params", ctx)
    store.publish(net, 0)
    t = LocalTransport()
    t.actor_endpoint(0)
    net0, _ = store.load()
    server = InferenceServer(t.server_endpoint(), net0, 0, store=store, slot=store.register_server(),
                             max_version_lag=1)
    assert server.behind() == 0
    store.publish(net, 1)
    store.publish(net, 2)
    assert server.behind() == 2
    stops = [False, False, True]
    server.wait_version_lag_bound(lambda: stops.pop(0))
    assert server.version == 2 and server.behind() == 0 and store.servers_loaded() == [2]
    assert server.stats.reloads == 1


def test_server_keeps_serving_while_a_published_file_is_not_visible_yet(tmp_path):
    """Shared storage across nodes: the board may announce a version before its file reaches this node."""
    g, net = _setup()
    store = ParameterStore(tmp_path / "params", mp.get_context("spawn"))
    store.publish(net, 0)
    t = LocalTransport()
    t.actor_endpoint(0)
    net0, _ = store.load()
    server = InferenceServer(t.server_endpoint(), net0, 0, store=store, slot=store.register_server())
    path1 = store.publish(net, 1)
    hidden = path1.with_name("hidden.pt")
    path1.rename(hidden)                                   # announced on the board, file not here yet
    assert server.maybe_reload() is False and server.version == 0 and server.stats.not_visible == 1
    hidden.rename(path1)                                   # it arrives
    assert server.maybe_reload() is True and server.version == 1 and server.stats.reloads == 1


def test_reporter_and_log_windows():
    class Q(list):
        def put(self, x):
            self.append(x)
    q = Q()
    rep = Reporter(q, "actor", 3, every=0.05)
    n = {"games": 0, "t_total": 0.0}
    assert not rep.maybe(lambda: dict(n))                # first period not over
    time.sleep(0.06)
    n["games"] = 5; n["t_total"] = 1.0
    assert rep.maybe(lambda: dict(n))
    time.sleep(0.06)
    n["games"] = 9; n["t_total"] = 2.0
    rep.final(lambda: dict(n))
    log = StatsLog()
    for s in q:
        log.add(s)
    assert log.ids("actor") == [3] and log.latest("actor", 3).final
    w = log.window("actor", 3, q[0].t, q[1].t)
    assert w["games"] == 4 and w["t_total"] == 1.0 and w["dt"] > 0
    assert log.window("actor", 3, q[0].t - 1, q[1].t) is None     # no snapshot at the left edge
    assert log.window_all("actor", q[0].t, q[1].t)["n"] == 1
    assert Reporter(None, "x", 0).maybe(lambda: {}) is False      # disabled: no-op


def _runtime(request, runtime: str) -> str:
    """The Ray path needs the session fixture (and the extra); the mp path nothing."""
    if runtime == "ray":
        request.getfixturevalue("ray_session")
    return runtime


@pytest.mark.parametrize("transport,runtime", [("queue", "mp"), ("socket", "mp"), ("slots", "mp"),
                                               ("queue", "ray"), ("socket", "ray"), ("slots", "ray")])
def test_async_driver_trains_and_reports(tmp_path, request, transport, runtime):
    cfg = AsyncConfig(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                      replay_ratio=2.0, min_positions=50, publish_every=10, total_steps=60, actors=2, servers=2,
                      games=4, groups=2, report_every=0.2, out_dir=str(tmp_path / "run"), ckpt_every=3,
                      transport=transport, runtime=_runtime(request, runtime))
    net, m, log = train_async(cfg, verbose=False)
    assert [r["version"] for r in m] == list(range(1, 7)) and m[-1]["step"] == 60
    assert m[-1]["samples_consumed"] == 60 * 16
    assert m[-1]["samples_consumed"] <= 2.0 * m[-1]["positions_generated"]      # the budget held
    assert m[-1]["window_version_max"] <= 6 and m[-1]["sampled_age_mean"] >= 0
    assert {s.kind for s in log.snapshots} == {"actor", "server", "replay", "trainer"}
    assert sorted(log.ids("actor")) == [0, 1] and log.latest("actor", 0).final
    assert sorted(log.ids("server")) == [0, 1] and all(log.latest("server", j).data["states"] > 0 for j in (0, 1))
    assert (tmp_path / "run" / "snapshots.jsonl").exists() and (tmp_path / "run" / "params" / "v000006.pt").exists()
    ck = tmp_path / "run" / "checkpoint"                      # a directory, written whole by the publisher
    run = json.loads((ck / "run.json").read_text())
    assert run["version"] == 6 and run["step"] == 60 and run["controller"]["samples_consumed"] == 60 * 16
    assert torch.load(ck / "buffer.pt", weights_only=False)["versions"].max() <= 6
    assert (ck / "model" / "net.pt").exists() and (ck / "model" / "optimizer.pt").exists()
    assert not (tmp_path / "run" / "checkpoint.tmp").exists()
    assert net.meta["version"] == 6                           # the returned net is the last published version
    reloaded = StatsLog.load(tmp_path / "run" / "snapshots.jsonl")
    assert len(reloaded.snapshots) == len(log.snapshots)


@pytest.mark.parametrize("runtime", ["mp", "ray"])
def test_two_ddp_learners_step_in_lockstep_on_the_global_batch(tmp_path, request, runtime):
    cfg = AsyncConfig(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                      replay_ratio=2.0, min_positions=50, publish_every=10, total_steps=40, actors=2, servers=1,
                      games=4, groups=2, report_every=0.2, out_dir=str(tmp_path / "run"), ckpt_every=2, learners=2,
                      runtime=_runtime(request, runtime))
    net, m, log = train_async(cfg, verbose=False)
    assert [r["version"] for r in m] == [1, 2, 3, 4] and m[-1]["step"] == 40
    assert m[-1]["samples_consumed"] == 40 * 16                 # the global batch, 8 per rank, counted once
    assert sorted(log.ids("trainer")) == [0, 1]
    for rank in (0, 1):                                          # both ranks stepped every step
        assert log.latest("trainer", rank).data["steps"] == 40 and log.latest("trainer", rank).final
    from async_az.probe import flatten, probe
    p = flatten(probe(log, m[-1]["t0"], m[-1]["t1"]))
    assert p["trainer_steps"] == 20 and 0 < p["ms_per_step"]    # probe: steps per rank over the last cycle
    assert (tmp_path / "run" / "params" / "v000004.pt").exists() and not (tmp_path / "run" / "params" / "v000005.pt").exists()
    assert json.loads((tmp_path / "run" / "checkpoint" / "run.json").read_text())["version"] == 4
    assert net.meta["version"] == 4


def test_single_strategy_refuses_two_learners():
    import pytest
    with pytest.raises(ValueError):
        train_async(AsyncConfig(total_steps=1, learners=2, strategy="single"), verbose=False)


@pytest.mark.parametrize("knob", ["stateful_node", "server_node"])
def test_missing_node_resource_fails_before_anything_starts(tmp_path, request, knob):
    """Pinning to a resource no node declared would leave the pinned roles pending forever."""
    _runtime(request, "ray")
    cfg = AsyncConfig(game="tictactoe", actors=1, total_steps=10, out_dir=str(tmp_path / "run"), runtime="ray",
                      **{knob: "no_such_node"})
    with pytest.raises(RuntimeError, match="no_such_node"):
        train_async(cfg, verbose=False)


def test_unknown_runtime_fails_before_anything_starts():
    import pytest
    assert AsyncConfig().runtime == "mp"
    with pytest.raises(ValueError, match="runtime"):
        train_async(AsyncConfig(total_steps=1, runtime="nope"), verbose=False)


@pytest.mark.parametrize("runtime", ["mp", "ray"])
def test_sigterm_finishes_the_cycle_and_checkpoints(tmp_path, request, runtime):
    """A graceful stop: SIGTERM to the driver completes the cycle, publishes, writes the checkpoint
    (which a plain kill would not) and exits 0 with the snapshot log on disk. On Ray the driver
    owns the session: it must come down with the run, leaving no Ray processes."""
    import subprocess as sp

    def ray_procs() -> set[str]:
        return set(sp.run(["pgrep", "-f", "raylet|gcs_server"], capture_output=True, text=True).stdout.split())

    if runtime == "ray":
        pytest.importorskip("ray")                        # the subprocess starts its own session
        before = ray_procs()                              # (this process may hold a session of its own)
    import os
    import signal
    import subprocess
    from pathlib import Path
    import sys
    import time
    run = tmp_path / "run"
    code = (
        "from async_az.async_loop import AsyncConfig, train_async\n"
        f"cfg = AsyncConfig(game='tictactoe', n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,\n"
        f"                  replay_ratio=2.0, min_positions=50, publish_every=10, max_time=600, actors=2, servers=1,\n"
        f"                  games=4, groups=2, report_every=0.2, out_dir={str(run)!r}, ckpt_every=10_000,\n"
        f"                  runtime={runtime!r})\n"
        "train_async(cfg, verbose=False)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1])
    try:
        t0 = time.time()
        while time.time() - t0 < 90:                      # wait for a few cycles, no checkpoint yet
            if len(read_jsonl(run / "metrics.jsonl")) >= 3:
                break
            assert proc.poll() is None, "the run died before producing cycles"
            time.sleep(0.2)
        else:
            pytest.fail("no cycles within 90 s")
        assert not (run / "checkpoint").exists()
        os.kill(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=90) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    if runtime == "ray":
        left = ray_procs() - before
        assert not left, f"Ray processes left behind: {left}"
    m = read_jsonl(run / "metrics.jsonl")
    ck = json.loads((run / "checkpoint" / "run.json").read_text())
    assert ck["version"] == m[-1]["version"] and ck["step"] == m[-1]["step"] == 10 * ck["version"]
    assert (run / "checkpoint" / "buffer.pt").exists() and (run / "checkpoint" / "model" / "optimizer.pt").exists()
    assert (run / "params" / f"v{ck['version']:06d}.pt").exists()
    assert int((run / "params" / "latest").read_text()) == ck["version"]
    assert (run / "snapshots.jsonl").exists()


def test_load_metrics_reads_an_older_runs_metrics_json(tmp_path):
    from async_az.async_loop import load_metrics
    rows = [{"version": v, "elapsed": float(v)} for v in (1, 2, 3)]
    (tmp_path / "metrics.json").write_text(json.dumps(rows))
    assert load_metrics(tmp_path) == rows and load_metrics(tmp_path, 2) == rows[:2]
    (tmp_path / "metrics.jsonl").write_text(json.dumps(rows[0]) + "\n")       # the JSON-lines file wins
    assert load_metrics(tmp_path) == rows[:1]


def _tiny(tmp_path, **kw):
    base = dict(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                replay_ratio=2.0, min_positions=50, publish_every=10, actors=2, servers=1, games=4, groups=2,
                report_every=0.2, out_dir=str(tmp_path / "run"))
    return AsyncConfig(**{**base, **kw})


@pytest.mark.parametrize("runtime", ["mp", "ray"])
def test_resume_continues_the_run(tmp_path, request, runtime):
    """Segment 1 ends at version 4 with a checkpoint; two versions published after it (a crash
    between checkpoints) are forgotten; segment 2 continues at version 5 with the same model,
    buffer, counters and elapsed time, and the metrics file is one contiguous run."""
    from agents.network import PolicyValueNet
    from async_az.params import ParameterStore
    run = tmp_path / "run"
    rt = _runtime(request, runtime)
    fast = TrackingConfig(perf_every=0.2, perf_window=0.5)
    net1, m1, _ = train_async(_tiny(tmp_path, total_steps=40, ckpt_every=4, runtime=rt), verbose=False, tracking=fast)
    assert [r["version"] for r in m1] == [1, 2, 3, 4]
    ck = json.loads((run / "checkpoint" / "run.json").read_text())
    assert ck["version"] == 4 and ck["resumes"] == 0 and ck["elapsed"] > 0
    buffer_positions = int(torch.load(run / "checkpoint" / "buffer.pt", weights_only=False)["block_sizes"].sum())
    # the crash: versions 5 and 6 reached the store and the metrics, the checkpoint stayed at 4
    store = ParameterStore(run / "params")
    store.publish(net1, 5, step=50); store.publish(net1, 6, step=60)
    with open(run / "metrics.jsonl", "a") as f:
        for v in (5, 6):
            f.write(json.dumps({**m1[-1], "version": v}) + "\n")
    ck_elapsed = ck["elapsed"]
    (run / "arena.jsonl").write_text("".join(json.dumps({"kind": "mcts", "version": v}) + "\n" for v in (2, 4, 6)))
    with open(run / "perf.jsonl", "a") as f:                           # (segment 1 may be too short for rows of its own)
        for e in (ck_elapsed - 0.5, ck_elapsed + 5):                    # one before the checkpoint, one after it
            f.write(json.dumps({"elapsed": e, "version": 4}) + "\n")
    perf1 = read_jsonl(run / "perf.jsonl")
    with pytest.raises(FileExistsError):
        train_async(_tiny(tmp_path, total_steps=80, runtime=rt), verbose=False)       # a used directory needs resume or fresh
    with pytest.raises(ValueError):
        train_async(_tiny(tmp_path, total_steps=80, hidden=32, resume=True, runtime=rt), verbose=False)   # architecture differs

    net2, m2, log = train_async(_tiny(tmp_path, total_steps=80, ckpt_every=100, resume=True, runtime=rt), verbose=False,
                                tracking=fast)
    assert [r["version"] for r in m2] == list(range(1, 9)) and m2[4]["step"] == 50 and m2[-1]["step"] == 80
    assert m2[:4] == m1                                                 # the old rows kept, the crash rows dropped
    assert read_jsonl(run / "metrics.jsonl") == m2
    assert m2[4]["elapsed"] > m1[-1]["elapsed"]                        # elapsed time continues
    assert m2[-1]["samples_consumed"] == 80 * 16                       # the controller counters continued
    assert m2[4]["positions"] >= buffer_positions                      # the window came back before new games
    assert m2[4]["window_version_max"] == 4 and m2[-1]["window_version_max"] >= 5   # played with v4 first, then newer
    assert sorted(int(f.stem[1:]) for f in (run / "params").glob("v*.pt")) == list(range(0, 9))
    assert PolicyValueNet.load(run / "params" / "v000004.pt").meta["version"] == 4   # republished checkpoint
    assert net2.meta["version"] == 8 and int((run / "params" / "latest").read_text()) == 8
    ck = json.loads((run / "checkpoint" / "run.json").read_text())
    assert ck["version"] == 8 and ck["resumes"] == 1 and ck["controller"]["samples_consumed"] == 80 * 16
    assert (run / "snapshots_to_v4.jsonl").exists() and (run / "snapshots.jsonl").exists()
    assert {s.kind for s in log.snapshots} == {"actor", "server", "replay", "trainer"}
    assert [r["version"] for r in read_jsonl(run / "arena.jsonl")] == [2, 4]   # v6 was measured on the lost timeline
    perf2 = read_jsonl(run / "perf.jsonl")
    kept = [r for r in perf1 if r["elapsed"] <= ck_elapsed]          # rows after the checkpoint (the crash row) are gone
    assert len(kept) == len(perf1) - 1 and perf2[:len(kept)] == kept and all(r["elapsed"] > ck_elapsed for r in perf2[len(kept):])
    assert all(b["elapsed"] - a["elapsed"] >= 0.15 for a, b in zip(perf2[len(kept):], perf2[len(kept) + 1:]))   # on the timer
    roles = [json.loads(line) for line in (run / "roles.jsonl").read_text().splitlines()]
    assert {r["segment"] for r in roles} == {0, 1} and sum(r["role"] == "learner" for r in roles) == 2

    # fresh: start over in the same directory
    net3, m3, _ = train_async(_tiny(tmp_path, total_steps=20, fresh=True, runtime=rt), verbose=False)
    assert [r["version"] for r in m3] == [1, 2] and net3.meta["version"] == 2
    assert sorted(int(f.stem[1:]) for f in (run / "params").glob("v*.pt")) == [0, 1, 2]
    assert {json.loads(line)["segment"] for line in (run / "roles.jsonl").read_text().splitlines()} == {0}


@pytest.mark.parametrize("runtime", ["mp", "ray"])
def test_resume_is_elastic_in_process_counts(tmp_path, request, runtime):
    """The checkpoint holds nothing about how many actors, servers or learners made it: a run
    saved by one learner continues under two DDP learners (same global batch, each rank loads
    the same model and optimizer state), more actors and servers."""
    run = tmp_path / "run"
    rt = _runtime(request, runtime)
    _, m1, _ = train_async(_tiny(tmp_path, total_steps=40, ckpt_every=4, actors=2, servers=1, runtime=rt), verbose=False)
    _, m2, log = train_async(_tiny(tmp_path, total_steps=80, ckpt_every=100, resume=True,
                                   actors=3, servers=2, learners=2, runtime=rt), verbose=False)
    assert [r["version"] for r in m2] == list(range(1, 9)) and m2[:4] == m1
    assert m2[-1]["samples_consumed"] == 80 * 16 and m2[-1]["step"] == 80         # the global batch, counted once
    assert sorted(log.ids("actor")) == [0, 1, 2] and sorted(log.ids("server")) == [0, 1]
    assert sorted(log.ids("trainer")) == [0, 1]
    ck = json.loads((run / "checkpoint" / "run.json").read_text())
    assert ck["version"] == 8 and ck["resumes"] == 1 and ck["config"]["learners"] == 2
