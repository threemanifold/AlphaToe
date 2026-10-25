"""The report builder: resampling a snapshot log onto a grid, converting old sweep rows, building the page."""
import json

from analysis.async_az import report
from async_az.stats import Snapshot, StatsLog


def _linear_log():
    """Two actors with linear counters, snapshots at different times; one server."""
    log = StatsLog()
    for i, (start, rate) in enumerate([(0.0, 100.0), (0.3, 200.0)]):
        for k in range(8):
            t = start + 0.5 * k
            log.add(Snapshot("actor", i, 1000.0 + t, {"states": rate * t, "positions": rate * t / 10, "games": 0,
                                                       "requests": 0, "t_wait": 0.25 * t, "t_total": t}))
    for k in range(8):
        t = 0.5 * k
        log.add(Snapshot("server", 0, 1000.0 + t, {"rounds": 10 * t, "states": 300 * t, "reloads": 0, "t_eval": 0.5 * t,
                                                    "t_io": 0.2 * t, "t_idle": 0.3 * t, "t_reload": 0.0,
                                                    "t_version_lag_wait": 0.0, "t_total": t, "version": 3}))
    return log


def test_series_resample_sums_processes_and_pools_shares():
    d = report.series_from_log(_linear_log(), bin_s=1.0)
    assert d["t"] == [1.0, 2.0, 3.0, 4.0]
    a = d["kinds"]["actor"]
    assert a["ids"] == [0, 1]
    # bin (0, 1]: actor 1 starts at 0.3 s, so only actor 0 counts; bin (3, 4]: past every span -> null
    assert abs(a["series"]["states/s"][0] - 100.0) < 1e-9 and a["series"]["states/s"][3] is None
    # bin (2, 3]: both actors valid: 100 + 200 states per second
    assert abs(a["series"]["states/s"][2] - 300.0) < 1e-9
    assert abs(a["series"]["share:t_wait"][2] - 0.25) < 1e-9 and abs(a["series"]["share:remainder"][2] - 0.75) < 1e-9
    assert abs(a["per_process"]["idle"]["1"][2] - 0.25) < 1e-9
    s = d["kinds"]["server"]
    assert abs(s["series"]["batch"][1] - 30.0) < 1e-9 and abs(s["series"]["eval_per_round_ms"][1] - 50.0) < 1e-9
    assert abs(s["series"]["share:t_idle"][1] - 0.3) < 1e-9 and s["gauges"]["version"][1] == 3
    assert s["series"]["batch"][3] is None


def test_convert_sweep_row_matches_probe_schema():
    r = {"games": 48, "groups": 2, "actors": 4, "servers": 1, "window": 60.0, "states_per_s": 21000.0,
         "positions_per_s": 260.0, "games_per_s": 5.0, "requests_per_s": 880.0,
         "actor": {"total": 60.0, "wait": 25.0}, "server": {"total": 60.0, "eval": 50.0, "io": 7.0, "idle": 2.0,
         "reload": 0.3, "lag_wait": 0.0, "reloads": 12, "rounds": 20000, "states": 1200000},
         "replay": {"window": 60.0, "sample": 0.5, "rounds": 240, "positions_added": 15000, "games_added": 300},
         "trainer": {"total": 60.0, "wait": 51.0, "steps": 240, "batches": 240}, "sims": 100, "hidden": 2048,
         "layers": 4, "batch": 256, "ratio": 4.0, "t": 0}
    f = report._convert_sweep_row(r)
    assert f["source"] == "idle_sweep" and f["actor_idle"] == 25 / 60 and f["mean_batch"] == 60.0
    assert f["trainer_idle"] == 51 / 60 and abs(f["ms_per_step"] - 37.5) < 1e-9 and f["bottleneck"] == "server"


def test_build_embeds_runs_and_details(tmp_path):
    probe = tmp_path / "probe.jsonl"
    probe.write_text(json.dumps({"preset": "small", "states_per_s": 1.0, "actors": 4, "servers": 1, "games": 48,
                                 "groups": 2, "hidden": 256, "n_layers": 2, "t": 0}) + "\n")
    log = tmp_path / "snap.jsonl"
    _linear_log().dump(log)
    runs = report.load_runs(probe, None)
    out = report.build(runs, {"x": log}, tmp_path / "r.html")
    html = out.read_text()
    assert "const DATA = {" in html and '"x": {"t": [1.0, 2.0, 3.0, 4.0]' in html and "run_id" in html
