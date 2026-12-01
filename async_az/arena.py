"""
Arena and housekeeping process: the run's strength measurements, and the pruning of its
weight files.

A child of the async driver (``AsyncConfig.arena``), or a standalone loop on a run directory
(``python -m async_az.arena --run NAME``). It polls ``params/latest``; when a measurement is
due (``every_seconds`` since the last one, or ``every_versions`` versions since the last
measured one, whichever comes first; 0 disables a trigger) it plays the newest version:

* against pure-rollout MCTS at ``mcts_sims`` (budget doubles after two consecutive scores of
  ``saturate`` or better, so the yardstick keeps discriminating);
* head-to-head against ``reference``, a fixed checkpoint file (the previous champion);
* head-to-head against itself ``self_gap`` versions earlier: the newest *measured* version at
  least that much older, which is always on disk because measured versions are kept.

Every game is played by the existing scripts (``analysis.alpha_zero.vs_mcts``,
``head_to_head``) in a subprocess with ``workers`` processes that hold their own copy of the
net: the arena never touches the inference servers, plays a fixed version while the run moves
on, and works on a finished directory. One JSON row per (version, opponent) goes to
``<run>/arena.jsonl``; score = (wins - losses) / games from the measured version's view.

Pruning after every poll: a weight file stays if its version was measured, is a multiple of
``keep_every``, or is among the last ``keep_last``; ``checkpoint/`` is never touched.
``keep_every`` 0 disables pruning. With both triggers at 0 the process only prunes.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ArenaConfig:
    every_seconds: float = 3600.0
    every_versions: int = 0
    games: int = 50
    az_sims: int = 400
    mcts_sims: int = 1600            # 0: no rollout-MCTS opponent
    saturate: float = 0.9
    reference: str | None = None     # checkpoint file (.pt) for the head-to-head
    self_gap: int = 0                # 0: no self comparison
    temp_moves: int = 6              # first plies sampled in the head-to-heads (so games differ)
    workers: int = 2
    keep_every: int = 100            # pruning (0: keep everything)
    keep_last: int = 10
    poll: float = 10.0


# ---------------------------------------------------------------------------- rows
def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def measured_versions(rows: list[dict]) -> set[int]:
    return {int(r["version"]) for r in rows}


def latest_version(run: Path) -> int | None:
    f = run / "params" / "latest"
    return int(f.read_text()) if f.exists() else None


def due(now: float, version: int, last_time: float | None, last_version: int | None, cfg: ArenaConfig) -> bool:
    """Whether ``version`` should be measured now. Never the same version twice; a fresh
    arena (nothing measured) measures at once."""
    if last_version is not None and version <= last_version:
        return False
    if last_version is None:
        return True
    by_time = cfg.every_seconds > 0 and last_time is not None and now - last_time >= cfg.every_seconds
    by_versions = cfg.every_versions > 0 and version - last_version >= cfg.every_versions
    return by_time or by_versions


def self_opponent(rows: list[dict], version: int, gap: int) -> int | None:
    """The newest measured version at least ``gap`` older than ``version`` (always on disk)."""
    older = [v for v in measured_versions(rows) if v <= version - gap]
    return max(older) if older else None


def mcts_budget(rows: list[dict], cfg: ArenaConfig) -> tuple[int, int]:
    """``(current budget, streak)`` replayed from the past mcts rows (so a resumed arena keeps
    its doubled budget)."""
    budget, streak = cfg.mcts_sims, 0
    for r in rows:
        if r.get("kind") != "mcts":
            continue
        budget = int(r["opponent"])
        streak = streak + 1 if r["score"] >= cfg.saturate else 0
        if streak >= 2:
            budget, streak = budget * 2, 0
    return budget, streak


# ---------------------------------------------------------------------------- games
def _run(cmd: list[str], stop=None, poll: float = 0.5) -> int:
    """Run ``cmd`` from the repo root in its own process group; ``stop()`` true ends it (the run
    is closing): the whole group is signalled, so the script's pool workers go with it."""
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)
    while p.poll() is None:
        if stop is not None and stop():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(10)
            return -1
        time.sleep(poll)
    return p.returncode


def play_mcts(game: str, ckpt: Path, mcts_sims: int, cfg: ArenaConfig, seed: int, out: Path, stop=None) -> dict | None:
    cmd = [sys.executable, "-m", "analysis.alpha_zero.vs_mcts", "--game", game, "--checkpoints", str(ckpt),
           "--mode", "az", "--az-sims", str(cfg.az_sims), "--mcts-sims", str(mcts_sims), "--games", str(cfg.games),
           "--workers", str(cfg.workers), "--seed", str(seed), "--out", str(out)]
    if _run(cmd, stop) != 0:
        return None
    r = json.loads(out.read_text())["results"][0]
    return {"wins": r["wins"], "draws": r["draws"], "losses": r["losses"]}


def play_h2h(game: str, a: Path, b: Path, cfg: ArenaConfig, seed: int, out: Path, stop=None) -> dict | None:
    cmd = [sys.executable, "-m", "analysis.alpha_zero.head_to_head", "--game", game, "--a", str(a), "--b", str(b),
           "--sims", str(cfg.az_sims), "--games", str(cfg.games), "--temp-moves", str(cfg.temp_moves),
           "--workers", str(cfg.workers), "--seed", str(seed), "--out", str(out)]
    if _run(cmd, stop) != 0:
        return None
    r = json.loads(out.read_text())
    return {"wins": r["wins"], "draws": r["draws"], "losses": r["losses"]}


def measure(run: Path, game: str, version: int, cfg: ArenaConfig, rows: list[dict], stop=None,
            log=print, on_row=None) -> list[dict]:
    """Play ``version`` against every configured opponent; append the rows to ``arena.jsonl``
    (and hand each to ``on_row``) and return them. A measurement cut short by ``stop`` writes
    nothing for that opponent."""
    ckpt = run / "params" / f"v{version:06d}.pt"
    scratch = run / "arena"
    scratch.mkdir(exist_ok=True)
    new: list[dict] = []

    def record(kind: str, opponent, tally: dict | None, t0: float, **extra) -> None:
        if tally is None:
            return
        row = {"kind": kind, "version": version, "opponent": opponent, "games": cfg.games, "az_sims": cfg.az_sims,
               **tally, "score": (tally["wins"] - tally["losses"]) / cfg.games,
               "seconds": round(time.time() - t0), "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        with open(run / "arena.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        new.append(row)
        if on_row is not None:
            on_row(row)
        log(f"{row['time']}  v{version:5d}  vs {kind} {str(opponent):>8}: W {row['wins']:3d} D {row['draws']:3d} "
            f"L {row['losses']:3d}  score {row['score']:+.2f}  ({row['seconds']} s)")

    if cfg.mcts_sims > 0:
        budget, _ = mcts_budget(rows, cfg)
        t0 = time.time()
        record("mcts", budget, play_mcts(game, ckpt, budget, cfg, version, scratch / f"v{version}_mcts.json", stop), t0)
    if cfg.reference:
        t0 = time.time()
        record("reference", str(cfg.reference),
               play_h2h(game, ckpt, Path(cfg.reference), cfg, version, scratch / f"v{version}_ref.json", stop), t0)
    if cfg.self_gap > 0:
        opp = self_opponent(rows, version, cfg.self_gap)
        if opp is not None:
            t0 = time.time()
            record("self", opp, play_h2h(game, ckpt, run / "params" / f"v{opp:06d}.pt", cfg, version,
                                         scratch / f"v{version}_self.json", stop), t0)
    return new


# ---------------------------------------------------------------------------- pruning
def prune(params: Path, keep: set[int], keep_every: int, keep_last: int) -> list[int]:
    """Remove weight files that are neither in ``keep`` (measured), a multiple of ``keep_every``,
    nor among the last ``keep_last`` published; returns the removed versions."""
    if keep_every <= 0:
        return []
    files = sorted((int(f.stem[1:]), f) for f in params.glob("v*.pt"))
    if not files:
        return []
    last = {v for v, _ in files[-max(keep_last, 1):]}
    removed = []
    for v, f in files:
        if v in keep or v % keep_every == 0 or v in last:
            continue
        f.unlink(missing_ok=True)
        removed.append(v)
    return removed


# ---------------------------------------------------------------------------- loop
def run_arena(run: Path, game: str, cfg: ArenaConfig, stop=None, log=print, max_measurements: int | None = None,
              on_row=None) -> None:
    """The loop: poll, measure when due, prune. ``stop()`` ends it (also mid-measurement);
    ``on_row(row)`` gets every row as it is written."""
    run = Path(run)
    rows = read_rows(run / "arena.jsonl")
    last_version = max(measured_versions(rows)) if rows else None
    last_time: float | None = None
    n = 0
    stop = stop or (lambda: False)
    while not stop():
        v = latest_version(run)
        if v is not None and due(time.time(), v, last_time, last_version, cfg) and \
                (max_measurements is None or n < max_measurements):
            new = measure(run, game, v, cfg, rows, stop, log, on_row)
            if new:
                rows += new
                last_version, last_time, n = v, time.time(), n + 1
                budget, _ = mcts_budget(rows, cfg)
                if cfg.mcts_sims > 0 and budget != int(new[0]["opponent"]) and new[0]["kind"] == "mcts":
                    log(f"saturated: rollout-MCTS budget -> {budget} sims")
        removed = prune(run / "params", measured_versions(rows), cfg.keep_every, cfg.keep_last)
        if removed:
            log(f"pruned {len(removed)} version(s) up to v{max(removed)}")
        if max_measurements is not None and n >= max_measurements:
            return
        t = time.time()
        while time.time() - t < cfg.poll and not stop():
            time.sleep(min(0.5, cfg.poll))


def run_arena_process(out_dir: str, game: str, cfg: ArenaConfig, stop_event, poll: float = 0.5,
                      report_queue=None) -> None:
    """Process entry point (the async driver's child). Every row also goes to the driver as
    ``("arena", 0, row)`` on ``report_queue``."""
    on_row = None
    if report_queue is not None:
        from .stats import hello
        report_queue.put(hello("arena", 0))
        on_row = lambda row: report_queue.put(("arena", 0, row))
    run_arena(Path(out_dir), game, cfg, stop=stop_event.is_set,
              log=lambda s: print(f"[arena] {s}", flush=True), on_row=on_row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under checkpoints/ or a directory")
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--every-seconds", type=float, default=3600); ap.add_argument("--every-versions", type=int, default=0)
    ap.add_argument("--games", type=int, default=50); ap.add_argument("--az-sims", type=int, default=400)
    ap.add_argument("--mcts-sims", type=int, default=1600); ap.add_argument("--saturate", type=float, default=0.9)
    ap.add_argument("--reference", default=None); ap.add_argument("--self-gap", type=int, default=0)
    ap.add_argument("--temp-moves", type=int, default=6); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep-every", type=int, default=100); ap.add_argument("--keep-last", type=int, default=10)
    ap.add_argument("--once", action="store_true", help="measure the newest version once and exit")
    args = ap.parse_args(argv)
    run = Path(args.run) if os.sep in args.run or Path(args.run).exists() else Path("checkpoints") / args.run
    cfg = ArenaConfig(args.every_seconds, args.every_versions, args.games, args.az_sims, args.mcts_sims, args.saturate,
                      args.reference, args.self_gap, args.temp_moves, args.workers, args.keep_every, args.keep_last)
    run_arena(run, args.game, cfg, max_measurements=1 if args.once else None)


if __name__ == "__main__":
    main()
