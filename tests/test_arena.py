"""The arena / pruning child (``async_az/arena.py``): triggers, opponents, budget, pruning as
pure functions; one real measurement through the game scripts on a tiny finished run; and
the child inside a driver run."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from async_az.arena import (ArenaConfig, due, measure, mcts_budget, prune, read_rows, run_arena,
                            self_opponent)
from async_az.async_loop import AsyncConfig, train_async
from async_az.tracking import Sink, TrackingConfig


def test_due_triggers():
    cfg = ArenaConfig(every_seconds=100, every_versions=5)
    assert due(0, 0, None, None, cfg)                       # nothing measured yet: now
    assert not due(50, 3, 0, 0, cfg)                        # neither trigger
    assert due(100, 3, 0, 0, cfg)                           # by time
    assert due(50, 5, 0, 0, cfg)                            # by versions
    assert not due(1000, 5, 0, 5, cfg) and not due(1000, 4, 0, 5, cfg)   # never the same version twice, never older
    assert not due(1000, 3, 0, 0, ArenaConfig(every_seconds=0, every_versions=5))   # time trigger disabled
    assert not due(1000, 30, 0, 0, ArenaConfig(every_seconds=0, every_versions=0))  # both disabled: only pruning


def test_stopped_match_takes_its_workers_along():
    import subprocess
    import sys
    import time
    from async_az.arena import _run
    marker = "arena_test_grandchild_7f3a"
    child = (f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', "
             f"'import time; {marker} = 1; time.sleep(60)']); time.sleep(60)")
    t0 = time.time()
    assert _run([sys.executable, "-c", child], stop=lambda: time.time() - t0 > 1.0, poll=0.1) == -1
    time.sleep(0.5)
    assert subprocess.run(["pgrep", "-f", marker], capture_output=True).returncode == 1   # none left


def test_self_opponent_and_budget():
    rows = [{"kind": "mcts", "version": v, "opponent": 100, "score": s} for v, s in ((0, -1.0), (10, 0.95), (25, 0.95))]
    assert self_opponent(rows, 40, 20) == 10 and self_opponent(rows, 40, 15) == 25 and self_opponent(rows, 5, 10) is None
    cfg = ArenaConfig(mcts_sims=100, saturate=0.9)
    assert mcts_budget([], cfg) == (100, 0)
    assert mcts_budget(rows[:2], cfg) == (100, 1)
    assert mcts_budget(rows, cfg) == (200, 0)              # doubled after two saturated scores in a row


def test_prune_keeps_measured_every_nth_and_last(tmp_path):
    params = tmp_path / "params"
    params.mkdir()
    for v in range(0, 23):
        (params / f"v{v:06d}.pt").write_bytes(b"x")
    assert prune(params, keep={7, 13}, keep_every=0, keep_last=3) == []          # disabled
    removed = prune(params, keep={7, 13}, keep_every=10, keep_last=3)
    left = sorted(int(f.stem[1:]) for f in params.glob("v*.pt"))
    assert left == [0, 7, 10, 13, 20, 21, 22] and sorted(removed) == [v for v in range(23) if v not in left]


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """A finished tictactoe run with versions 0..4 on disk."""
    out = tmp_path_factory.mktemp("arena") / "run"
    cfg = AsyncConfig(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                      replay_ratio=2.0, min_positions=50, publish_every=10, total_steps=40, actors=2, servers=1,
                      games=4, groups=2, report_every=0.2, out_dir=str(out), ckpt_every=100)
    train_async(cfg, verbose=False)
    return out


def test_measure_plays_every_opponent_and_prunes(tiny_run):
    run = tiny_run
    cfg = ArenaConfig(games=4, az_sims=4, mcts_sims=8, reference=str(run / "params" / "v000001.pt"), self_gap=2,
                      temp_moves=1, workers=1, keep_every=2, keep_last=1)
    rows = [{"kind": "mcts", "version": 1, "opponent": 8, "score": 0.0}]     # v1 measured earlier
    (run / "arena.jsonl").write_text(json.dumps(rows[0]) + "\n")
    lines = []
    new = measure(run, "tictactoe", 4, cfg, rows, log=lines.append)
    assert [r["kind"] for r in new] == ["mcts", "reference", "self"]
    assert new[0]["opponent"] == 8 and new[1]["opponent"].endswith("v000001.pt") and new[2]["opponent"] == 1
    for r in new:
        assert r["version"] == 4 and r["wins"] + r["draws"] + r["losses"] == 4 and -1 <= r["score"] <= 1
        assert r["score"] == (r["wins"] - r["losses"]) / 4
    assert len(read_rows(run / "arena.jsonl")) == 4 and len(lines) == 3
    removed = prune(run / "params", {1, 4}, cfg.keep_every, cfg.keep_last)
    assert removed == [3] and sorted(int(f.stem[1:]) for f in (run / "params").glob("v*.pt")) == [0, 1, 2, 4]
    # the loop on a finished directory: nothing newer than v4 -> one more measurement is not due
    run_arena(run, "tictactoe", ArenaConfig(**{**cfg.__dict__, "poll": 0.01}), max_measurements=1,
              stop=lambda: True)


class _Recorder(Sink):
    def __init__(self):
        self.rows = {"hello": [], "cycle": [], "perf": [], "arena": []}
        self.closed = False

    def hello(self, role): self.rows["hello"].append(role)
    def cycle(self, row): self.rows["cycle"].append(row)
    def perf(self, row): self.rows["perf"].append(row)
    def arena(self, row): self.rows["arena"].append(row)
    def close(self): self.closed = True


@pytest.mark.parametrize("runtime", ["mp", "ray"])
def test_driver_runs_the_arena_child(tmp_path, request, runtime):
    if runtime == "ray":
        request.getfixturevalue("ray_session")
    out = tmp_path / "run"
    arena = ArenaConfig(every_seconds=0, every_versions=1, games=2, az_sims=4, mcts_sims=8, workers=1,
                        keep_every=2, keep_last=2, poll=0.2)
    cfg = AsyncConfig(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                      replay_ratio=2.0, min_positions=50, publish_every=10, max_time=12, actors=2, servers=1,
                      games=4, groups=2, report_every=0.2, out_dir=str(out), ckpt_every=100, arena=arena,
                      runtime=runtime)
    sink = _Recorder()
    _, m, _ = train_async(cfg, verbose=False, tracking=TrackingConfig(perf_every=1.0, perf_window=2.0), sinks=[sink])
    rows = read_rows(out / "arena.jsonl")
    assert rows and rows[0]["version"] == 0 and all(r["kind"] == "mcts" for r in rows)
    # the driver's streams: arena rows as they are written, every role's hello, perf rows on the timer
    assert sink.rows["arena"] and sink.rows["arena"] == rows[:len(sink.rows["arena"])]
    assert sink.rows["cycle"] == m and sink.closed
    roles = {(r["role"], r["id"]): r for r in sink.rows["hello"]}
    assert set(roles) == {("learner", 0), ("replay", 0), ("server", 0), ("actor", 0), ("actor", 1), ("arena", 0)}
    assert roles[("learner", 0)]["device"] == "cpu" and roles[("server", 0)]["device_name"] and "torch" in roles[("server", 0)]
    assert read_rows(out / "roles.jsonl") == [{"segment": 0, **r} for r in sink.rows["hello"]]
    perf = sink.rows["perf"]
    assert len(perf) >= 3 and read_rows(out / "perf.jsonl") == perf
    assert [r["elapsed"] for r in perf] == sorted(r["elapsed"] for r in perf)
    assert "states_per_s" in perf[-1] and "server_lag_mean" in perf[-1]        # (early rows predate the actors)
    assert all(r[f"{k}_dt"] <= 2.0 + 1.0 for r in perf for k in ("actor", "server", "trainer", "replay") if f"{k}_dt" in r)   # window + a report period (stretched under load)
    kept = sorted(int(f.stem[1:]) for f in (out / "params").glob("v*.pt"))
    measured = {r["version"] for r in rows}
    last = m[-1]["version"]
    assert all(v in measured or v % 2 == 0 or v >= last - 1 for v in kept) and last in kept
    with pytest.raises(ValueError):
        train_async(AsyncConfig(total_steps=1, arena=arena), verbose=False)    # the arena needs out_dir
