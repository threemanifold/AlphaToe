"""The probe: aggregation over a synthetic log, and read mode equals the live metrics row."""
import math

from async_az.async_loop import AsyncConfig, train_async
from async_az.tracking import TrackingConfig
from async_az.probe import flatten, format_probe, probe
from async_az.stats import Snapshot, StatsLog


def _log():
    log = StatsLog()
    z = {"games": 0, "positions": 0, "requests": 0, "states": 0, "t_wait": 0.0, "t_total": 0.0}
    for i in (0, 1):
        log.add(Snapshot("actor", i, 100.0, dict(z)))
    log.add(Snapshot("actor", 0, 110.0, {"games": 1, "positions": 10, "requests": 100, "states": 1000, "t_wait": 4.0, "t_total": 10.0}))
    log.add(Snapshot("actor", 1, 110.0, {"games": 2, "positions": 20, "requests": 200, "states": 2000, "t_wait": 6.0, "t_total": 10.0}))
    sz = {"rounds": 0, "states": 0, "reloads": 0, "t_eval": 0.0, "t_io": 0.0, "t_idle": 0.0, "t_reload": 0.0,
          "t_version_lag_wait": 0.0, "t_total": 0.0, "version": 0}
    log.add(Snapshot("server", 0, 100.0, dict(sz)))
    log.add(Snapshot("server", 0, 110.0, {**sz, "rounds": 100, "states": 3000, "t_eval": 5.0, "t_io": 2.0, "t_idle": 3.0,
                                          "t_total": 10.0, "version": 7}))
    tz = {"steps": 0, "version": 0, "batches": 0, "t_wait": 0.0, "t_total": 0.0}
    log.add(Snapshot("trainer", 0, 100.0, dict(tz)))
    log.add(Snapshot("trainer", 0, 110.0, {**tz, "steps": 20, "batches": 20, "t_wait": 8.0, "t_total": 10.0, "version": 7}))
    rz = {"positions": 400, "games": 40, "games_added": 0, "positions_added": 0, "positions_generated": 0,
          "samples_consumed": 0, "samples_owed": 0.0, "sampled_age_mean": 0.0, "rounds": 0, "pending": 0,
          "t_sample": 0.0, "t_ingest": 0.0, "t_total": 0.0, "on_braked": 0.0}
    log.add(Snapshot("replay", 0, 100.0, dict(rz)))
    log.add(Snapshot("replay", 0, 110.0, {**rz, "positions": 500, "games": 50, "games_added": 3, "positions_added": 30,
                                          "positions_generated": 30, "samples_consumed": 120, "samples_owed": 5.0,
                                          "sampled_age_mean": 2.5, "rounds": 20, "t_sample": 0.1, "t_ingest": 0.2,
                                          "t_total": 10.0, "on_braked": 1.0}))
    return log


def test_probe_aggregates_counts_times_and_gauges():
    p = probe(_log(), 100.0, 110.0)
    A, S, T, R = (p.kinds[k] for k in ("actor", "server", "trainer", "replay"))
    assert A.n == 2 and A.counts["states"] == 3000 and A.times["t_wait"] == 5.0
    assert A.times_min["t_wait"] == 4.0 and A.times_max["t_wait"] == 6.0 and A.remainder == 5.0
    assert A.sections == ["t_wait"] and R.states == ["on_braked"] and R.sections == ["t_sample", "t_ingest"]
    assert "positions" not in R.counts and R.end["positions"] == 500 and R.end["sampled_age_mean"] == 2.5
    d = p.derived
    assert d["states_per_s"] == 300 and d["positions_per_s"] == 3 and d["games_per_s"] == 0.3
    assert d["actor_idle"] == 0.5 and d["states_per_position"] == 100
    assert d["mean_batch"] == 30 and d["server_idle"] == 0.3 and d["eval_per_round_ms"] == 50 and d["rounds_per_s"] == 10
    assert d["trainer_idle"] == 0.8 and d["ms_per_step"] == 100 and d["steps_per_s"] == 2
    assert math.isclose(d["ms_per_batch"], 5.0) and d["realized_ratio"] == 4.0 and d["replay_braked"] == 0.1
    assert d["buffer_positions"] == 500
    assert p.bottleneck == "server"
    f = flatten(p)
    assert f["actor_t_wait_min"] == 4.0 and f["actor_t_wait_max"] == 6.0 and f["server_rounds"] == 100
    assert f["replay_t_remainder"] == 9.7 and f["bottleneck"] == "server"
    text = format_probe(p)
    assert "bottleneck: server" in text and "braked on" in text and "(40%..60%)" in text


def test_probe_derives_server_lag():
    log = _log()
    base = log.latest("server", 0).data
    lag = {"lag_states": 0, "on_lag0": 0.0, "on_lag1": 0.0, "on_lag2": 0.0, "on_lag3": 0.0, "lag": 0}
    log.add(Snapshot("server", 0, 100.0, {**{k: 0 for k in base}, **lag}))
    log.add(Snapshot("server", 0, 120.0, {**base, "states": 3000, "t_total": 20.0, **lag, "lag_states": 1500,
                                          "on_lag0": 10.0, "on_lag1": 8.0, "on_lag3": 2.0, "lag": 1}))
    p = probe(log, 100.0, 120.0)
    d = p.derived
    assert d["server_lag_mean"] == 0.5
    assert (d["server_lag0"], d["server_lag1"], d["server_lag2"], d["server_lag3"]) == (0.5, 0.4, 0.0, 0.1)
    assert "lag" not in p.kinds["server"].counts and p.kinds["server"].end["lag"] == 1    # a gauge


def test_probe_skips_processes_without_both_edges():
    log = _log()
    log.add(Snapshot("actor", 2, 105.0, {"games": 0, "positions": 0, "requests": 0, "states": 0, "t_wait": 0.0, "t_total": 0.0}))
    p = probe(log, 100.0, 110.0)
    assert p.kinds["actor"].n == 2                       # actor 2 has no snapshot at or before t0


def test_read_mode_equals_live_perf_rows_and_trainer_reports_on_the_timer(tmp_path):
    from async_az.tracking import read_jsonl
    cfg = AsyncConfig(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                      replay_ratio=2.0, min_positions=50, publish_every=10, max_time=6, actors=2, servers=1,
                      games=4, groups=2, report_every=0.1, out_dir=str(tmp_path / "run"), ckpt_every=3)
    _, m, log = train_async(cfg, verbose=False, tracking=TrackingConfig(perf_every=0.5, perf_window=1.0))
    assert len(log.of("trainer")) > len(m) + 1              # timer snapshots, not only the per-version ones
    assert "states_per_s" not in m[-1] and "selfplay_length" in m[-1]      # version rows carry no probe
    saved = StatsLog.load(tmp_path / "run" / "snapshots.jsonl")
    rows = read_jsonl(tmp_path / "run" / "perf.jsonl")
    assert len(rows) >= 3
    for row in rows:                                         # the live rows equal a post-hoc probe of the saved log
        f = flatten(probe(saved, row["t0"], row["t1"]))
        assert set(f) <= set(row)
        for k, v in f.items():
            if isinstance(v, float):
                assert math.isclose(row[k], v, rel_tol=1e-9, abs_tol=1e-12), k
            else:
                assert row[k] == v, k
    assert rows[-1]["bottleneck"] in {"actor", "server", "trainer", "replay"}
