"""Build a self-contained HTML report of the async system's measurements.

    uv run python -m analysis.async_az.report
    uv run python -m analysis.async_az.report --log uttt_async_1=checkpoints/async_uttt_1/snapshots.jsonl

Two views in one file, data embedded, no server, no dependencies:

* **Runs**: one row per probe run (``results/probe.jsonl``; ``--old-sweep`` adds the earlier
  full-system sweep rows converted to the same flat schema), every flattened probe
  field as an optional column, grouping by preset, sorting, and deltas against a chosen
  baseline row.
* **Run detail**: a run's ``snapshots.jsonl`` resampled onto a 1 s grid (cumulative counters
  interpolated at the bin edges, then differenced) into per-interval rates and shares for every
  process, plotted over time with per-process lines for the idle shares; for a chosen window
  the distribution of each series (mean, median, p10, p90, std) rather than the probe's two-edge
  mean.

Logs are found from the ``snapshots`` path recorded in each probe row, plus ``--log name=path``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from async_az.stats import StatsLog

HERE = Path(__file__).parent
RESULTS = HERE / "results"
TEMPLATE = HERE / "report" / "template.html"


# ---------------------------------------------------------------- runs table
def load_runs(probe_path: Path, old_sweep: Path | None) -> list[dict]:
    rows: list[dict] = []
    if probe_path.exists():
        for line in probe_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                r.setdefault("source", "probe")
                rows.append(r)
    if old_sweep and old_sweep.exists():
        for line in old_sweep.read_text().splitlines():
            if line.strip():
                rows.append(_convert_sweep_row(json.loads(line)))
    for i, r in enumerate(rows):
        r["run_id"] = i
        r["label"] = _label(r)
    return rows


def _label(r: dict) -> str:
    net = f"mlp {r.get('n_layers', '?')}x{r.get('hidden', '?')}"
    return f"{r.get('preset') or r.get('source')} {net} A{r.get('actors')} S{r.get('servers')} G{r.get('games')}K{r.get('groups')}"


def _convert_sweep_row(r: dict) -> dict:
    """The step 5/6 full-system sweep rows (nested dicts) into the flat probe schema."""
    a, s, rp, t = r["actor"], r["server"], r["replay"], r.get("trainer", {})
    out = dict(source="idle_sweep", preset=None, commit=None, host=None, t=r.get("t"), warmup=120, window=r["window"],
               game="ultimate", n_simulations=r.get("sims"), hidden=r.get("hidden"), n_layers=r.get("layers"),
               batch_size=r.get("batch"), replay_ratio=r.get("ratio"), actors=r["actors"], servers=r["servers"],
               games=r["games"], groups=r["groups"],
               states_per_s=r["states_per_s"], positions_per_s=r["positions_per_s"], games_per_s=r["games_per_s"],
               requests_per_s=r["requests_per_s"], actor_idle=a["wait"] / a["total"],
               actor_t_wait=a["wait"], actor_t_total=a["total"], actor_t_remainder=a["total"] - a["wait"],
               mean_batch=s["states"] / max(s["rounds"], 1), rounds_per_s=s["rounds"] / s["total"],
               eval_per_round_ms=1e3 * s["eval"] / max(s["rounds"], 1),
               server_idle=s["idle"] / s["total"], server_eval=s["eval"] / s["total"], server_io=s["io"] / s["total"],
               server_reload=s["reload"] / s["total"], server_t_eval=s["eval"], server_t_io=s["io"], server_t_idle=s["idle"],
               server_t_reload=s["reload"], server_t_total=s["total"], server_rounds=s["rounds"], server_states=s["states"],
               server_reloads=s["reloads"], replay_sample=rp["sample"] / rp["window"], ms_per_batch=1e3 * rp["sample"] / max(rp["rounds"], 1),
               replay_rounds=rp["rounds"], replay_positions_added=rp["positions_added"], replay_games_added=rp["games_added"],
               buffer_positions=r.get("buffer_positions"))
    if t:
        out.update(trainer_idle=t["wait"] / t["total"], trainer_t_wait=t["wait"], trainer_t_total=t["total"],
                   trainer_t_remainder=t["total"] - t["wait"], trainer_steps=t["steps"], steps_per_s=t["steps"] / t["total"],
                   ms_per_step=1e3 * (t["total"] - t["wait"]) / max(t["steps"], 1))
    idle = {k: out[k] for k in ("actor_idle", "server_idle", "trainer_idle") if k in out}
    out["bottleneck"] = min(idle, key=idle.get).split("_")[0] if idle else None
    return out


# ---------------------------------------------------------------- run detail: resampled series
def series_from_log(log: StatsLog, bin_s: float = 1.0) -> dict:
    """Per kind: time grid (seconds from the log's first snapshot) and named series per bin.

    Cumulative values are linearly interpolated at the bin edges and differenced, so processes
    with unaligned snapshot times land on one grid; bins outside a process's own snapshot span
    are null. Counters are summed over processes, section shares are pooled
    (sum of section seconds / sum of total seconds) with the per-process shares kept for the idle
    section, gauges are read at the bin's end."""
    if not log.snapshots:
        return {}
    t_first = min(s.t for s in log.snapshots)
    t_last = max(s.t for s in log.snapshots)
    edges = np.arange(0.0, (t_last - t_first) + bin_s, bin_s)
    if len(edges) < 2:
        return {}
    grid = edges[1:]
    out: dict = {"t": grid.tolist(), "bin": bin_s, "kinds": {}}
    for kind in sorted({s.kind for s in log.snapshots}):
        per_id: dict[int, dict[str, np.ndarray]] = {}
        spans: dict[int, tuple[float, float]] = {}
        for i in log.ids(kind):
            ss = sorted(log.of(kind, i), key=lambda s: s.t)
            if len(ss) < 2:
                continue
            ts = np.array([s.t - t_first for s in ss])
            keys = [k for k in ss[-1].data if isinstance(ss[-1].data[k], (int, float)) and not isinstance(ss[-1].data[k], bool)]
            vals = {k: np.array([float(s.data.get(k, 0.0)) for s in ss]) for k in keys}
            at_edges = {k: np.interp(edges, ts, v) for k, v in vals.items()}
            valid = (edges[1:] <= ts[-1] + 1e-9) & (edges[:-1] >= ts[0] - 1e-9)
            per_id[i] = {"valid": valid, **{k: np.diff(v) for k, v in at_edges.items()}, **{f"end:{k}": v[1:] for k, v in at_edges.items()}}
            spans[i] = (float(ts[0]), float(ts[-1]))
        if not per_id:
            continue
        ids = sorted(per_id)
        any_valid = np.any([per_id[i]["valid"] for i in ids], axis=0)
        keys = sorted({k for i in ids for k in per_id[i] if ":" not in k and k != "valid"})
        tkeys = [k for k in keys if k.startswith(("t_", "on_"))]
        ckeys = [k for k in keys if k not in tkeys]

        def pooled(k):           # sum over processes of a delta, null where no process has data
            a = np.zeros(len(grid))
            for i in ids:
                d = per_id[i].get(k)
                if d is not None:
                    a += np.where(per_id[i]["valid"], d, 0.0)
            return np.where(any_valid, a, np.nan)

        tot = pooled("t_total")
        ser: dict[str, list] = {}
        for k in ckeys:
            ser[f"{k}/s"] = (pooled(k) / bin_s).tolist()
        for k in tkeys:
            if k == "t_total":
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                ser[f"share:{k}"] = (pooled(k) / tot).tolist()
        with np.errstate(invalid="ignore", divide="ignore"):
            rem = tot - sum(pooled(k) for k in tkeys if k not in ("t_total",) and k.startswith("t_"))
            ser["share:remainder"] = (rem / tot).tolist()
        idle_key = {"actor": "t_wait", "server": "t_idle", "trainer": "t_wait"}.get(kind)
        per_proc: dict[str, dict[int, list]] = {}
        if idle_key and idle_key in tkeys:
            per_proc["idle"] = {}
            for i in ids:
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = per_id[i][idle_key] / per_id[i]["t_total"]
                per_proc["idle"][i] = np.where(per_id[i]["valid"], v, np.nan).tolist()
        # derived per bin
        c = {k: pooled(k) for k in ckeys}
        with np.errstate(invalid="ignore", divide="ignore"):
            if kind == "server" and "rounds" in c:
                ser["batch"] = (c["states"] / c["rounds"]).tolist()
                ser["eval_per_round_ms"] = (1e3 * pooled("t_eval") / c["rounds"]).tolist()
            if kind == "trainer" and ("batches" in c or "steps" in c):
                # per batch, not per the driver's ``steps`` counter: that one jumps by publish_every
                # at the end of a cycle, after the time was spent
                ser["ms_per_step"] = (1e3 * rem / c.get("batches", c.get("steps"))).tolist()
            if kind == "replay" and "rounds" in c:
                ser["ms_per_batch"] = (1e3 * pooled("t_sample") / c["rounds"]).tolist()
        gauges = {}
        for k in ("samples_owed", "sampled_age_mean", "sampled_age_max", "positions", "games", "pending", "version"):
            if any(f"end:{k}" in per_id[i] for i in ids):
                a = np.full(len(grid), np.nan)
                for i in ids:
                    if f"end:{k}" in per_id[i]:
                        a = np.where(per_id[i]["valid"], per_id[i][f"end:{k}"], a) if kind != "actor" else a
                gauges[k] = a.tolist()
        out["kinds"][kind] = {"ids": ids, "series": ser, "per_process": per_proc, "gauges": gauges, "spans": spans}
    return _nan_to_none(out)


def _nan_to_none(o):
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, dict):
        return {str(k): _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    return o


# ---------------------------------------------------------------- build
def build(runs: list[dict], logs: dict[str, Path], out: Path, bin_s: float = 1.0) -> Path:
    details = {}
    for name, path in logs.items():
        if path.exists():
            details[name] = series_from_log(StatsLog.load(path), bin_s)
    data = {"generated": time.strftime("%Y-%m-%d %H:%M"), "runs": runs, "details": details}
    html = TEMPLATE.read_text().replace("/*DATA*/", json.dumps(data, allow_nan=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS / "probe.jsonl"))
    ap.add_argument("--old-sweep", default=None, help="also show the 2026-10-20 full-system sweep rows (results/idle_sweep.jsonl)")
    ap.add_argument("--log", action="append", default=[], metavar="NAME=PATH", help="extra snapshot logs")
    ap.add_argument("--out", default=str(RESULTS / "report.html"))
    ap.add_argument("--bin", type=float, default=1.0, help="resampling bin for the detail view, seconds")
    args = ap.parse_args(argv)
    runs = load_runs(Path(args.runs), Path(args.old_sweep) if args.old_sweep else None)
    logs: dict[str, Path] = {}
    for r in runs:
        p = r.get("snapshots")
        if p and Path(p).exists():
            name = f"run{r['run_id']} {r['label']}"
            logs[name] = Path(p)
            r["detail"] = name
    for spec in args.log:
        name, _, path = spec.partition("=")
        logs[name] = Path(path)
    out = build(runs, logs, Path(args.out), args.bin)
    print(f"wrote {out}  ({len(runs)} runs, {len([n for n in logs if logs[n].exists()])} detail logs)")


if __name__ == "__main__":
    main()
