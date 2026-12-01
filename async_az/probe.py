"""
The probe (step 6b): one definition of how the system spent a window of time, used by the
driver's per-version metrics, the benchmarks and the post-hoc reader of a saved snapshot log.

``probe(log, t0, t1)`` differences every process's snapshots at the window edges (see
``StatsLog.window``) and aggregates per process kind: counters summed, seconds as the mean
over processes with the slowest and fastest kept, so a straggler shows. The generic part knows
no section names: every ``t_*`` key is a section, ``on_*`` a state, ``t_total`` the loop time,
and what is left of ``t_total`` after the sections is the untimed remainder (search work for an
actor, stepping for the trainer). Gauges carried in a snapshot (buffer size, version ages,
owed samples) are not deltas; they are read at the window's end (``KindProbe.end``).

On top of that sit the derived numbers (states/s, batch, eval per round, ms per step, the
realized replay ratio, ...) and the verdict: the kind with the smallest idle share is the
bottleneck. ``format_probe`` prints it, ``flatten`` makes one flat dict for JSON lines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .stats import StatsLog

# the section that is "idle" for each kind; None: the untimed remainder (the replay process
# waits on its connections untimed)
IDLE = {"actor": "t_wait", "server": "t_idle", "trainer": "t_wait", "replay": None}
ORDER = ("actor", "server", "trainer", "replay")      # report order
# snapshot keys that are gauges, not cumulative counters, per kind (an actor's ``positions`` is
# a counter; the replay buffer's ``positions`` is its current size)
GAUGES = {"replay": {"positions", "games", "samples_owed", "trainer_version", "generation_blocked", "pending",
                     "window_age_mean", "window_age_max", "window_version_min", "window_version_max",
                     "sampled_age_mean", "sampled_age_max", "selfplay_games", "selfplay_length",
                     "selfplay_first_win", "selfplay_draw", "selfplay_first_loss"},
          "server": {"version", "lag"}, "trainer": {"version"}}


@dataclass
class KindProbe:
    kind: str
    n: int                                   # processes with snapshots at both edges
    dt: float                                # mean window length
    counts: dict[str, float]                 # counter deltas, summed over processes
    times: dict[str, float]                  # mean seconds per process: t_* sections, t_total, on_* states
    times_min: dict[str, float]
    times_max: dict[str, float]
    end: dict[str, float]                    # mean value of every numeric key at the window's end (gauges)

    @property
    def sections(self) -> list[str]:
        return [k for k in self.times if k.startswith("t_") and k != "t_total"]

    @property
    def states(self) -> list[str]:
        return [k for k in self.times if k.startswith("on_")]

    @property
    def total(self) -> float:
        return self.times.get("t_total", 0.0)

    @property
    def remainder(self) -> float:
        return self.total - sum(self.times[k] for k in self.sections)

    def share(self, key: str) -> float:
        v = self.remainder if key == "remainder" else self.times.get(key, 0.0)   # older logs lack newer sections
        return v / self.total if self.total else 0.0

    @property
    def idle_share(self) -> float:
        key = IDLE.get(self.kind)
        return self.share("remainder" if key is None else key) if (key is None or key in self.times) else 0.0


@dataclass
class Probe:
    t0: float
    t1: float
    kinds: dict[str, KindProbe]
    derived: dict[str, float] = field(default_factory=dict)
    bottleneck: str | None = None


def probe(log: StatsLog, t0: float, t1: float) -> Probe:
    kinds: dict[str, KindProbe] = {}
    present = {s.kind for s in log.snapshots}
    for kind in [k for k in ORDER if k in present] + sorted(present - set(ORDER)):
        per: list[dict] = []
        ends: list[dict] = []
        for i in log.ids(kind):
            w = log.window(kind, i, t0, t1)
            if w is None:
                continue
            per.append(w)
            ends.append(log.at(kind, i, t1).data)
        if not per:
            continue
        n = len(per)
        keys = [k for k in per[0] if k != "dt"]
        tkeys = [k for k in keys if k.startswith(("t_", "on_"))]
        ckeys = [k for k in keys if k not in tkeys and k not in GAUGES.get(kind, ())]
        kinds[kind] = KindProbe(
            kind=kind, n=n, dt=sum(w["dt"] for w in per) / n,
            counts={k: sum(w.get(k, 0) for w in per) for k in ckeys},
            times={k: sum(w.get(k, 0) for w in per) / n for k in tkeys},
            times_min={k: min(w.get(k, 0) for w in per) for k in tkeys},
            times_max={k: max(w.get(k, 0) for w in per) for k in tkeys},
            end={k: sum(e.get(k, 0) for e in ends) / n for k in ends[0] if isinstance(ends[0][k], (int, float))})
    p = Probe(t0, t1, kinds)
    p.derived = _derive(kinds)
    cands = [(k.idle_share, name) for name, k in kinds.items() if k.total > 0]
    p.bottleneck = min(cands)[1] if cands else None
    return p


def _derive(kinds: dict[str, KindProbe]) -> dict[str, float]:
    d: dict[str, float] = {}
    A, S, T, R = (kinds.get(k) for k in ("actor", "server", "trainer", "replay"))
    if A and A.dt > 0:
        c = A.counts
        d.update(states_per_s=c.get("states", 0) / A.dt, positions_per_s=c.get("positions", 0) / A.dt,
                 games_per_s=c.get("games", 0) / A.dt, requests_per_s=c.get("requests", 0) / A.dt,
                 actor_idle=A.idle_share)
        if c.get("positions"):
            d["states_per_position"] = c["states"] / c["positions"]
    if S and S.total > 0:
        c = S.counts
        rounds = max(c.get("rounds", 0), 1)
        d.update(mean_batch=c.get("states", 0) / rounds, rounds_per_s=c.get("rounds", 0) / (S.n * S.dt),
                 eval_per_round_ms=1e3 * S.n * S.times.get("t_eval", 0) / rounds,
                 server_idle=S.idle_share, server_eval=S.share("t_eval"), server_io=S.share("t_io"),
                 empty_takes_per_s=c.get("empty", 0) / (S.n * S.dt),
                 server_reload=S.share("t_reload"), server_version_lag_wait=S.share("t_version_lag_wait"))
        if c.get("states"):              # the mean lag of the network that answered an evaluation
            d["server_lag_mean"] = c.get("lag_states", 0) / c["states"]
        for name in ("lag0", "lag1", "lag2", "lag3"):     # time shares 0, 1, 2, >= 3 versions behind
            if f"on_{name}" in S.times:
                d[f"server_{name}"] = S.share(f"on_{name}")
    if T and T.total > 0:
        steps = T.counts.get("steps", 0) / T.n      # every rank steps in lockstep: per rank, not summed
        d.update(steps_per_s=steps / T.dt if T.dt else 0.0, trainer_idle=T.idle_share,
                 ms_per_step=1e3 * T.remainder / steps if steps else 0.0)
    if R and R.total > 0:
        c = R.counts
        if R.dt > 0:                       # the training-side headline: samples the learners consumed per second
            d["trained_per_s"] = c.get("samples_consumed", 0) / R.dt
        d.update(replay_sample=R.share("t_sample"), replay_ingest=R.share("t_ingest"),
                 replay_braked=R.share("on_braked") if "on_braked" in R.times else 0.0,
                 ms_per_batch=1e3 * R.times.get("t_sample", 0) / max(c.get("rounds", 0), 1),
                 buffer_positions=R.end.get("positions", 0))
        if c.get("positions_generated"):
            d["realized_ratio"] = c.get("samples_consumed", 0) / c["positions_generated"]
    return d


def flatten(p: Probe) -> dict[str, float]:
    """One flat dict: the derived numbers, then per kind ``<kind>_<key>`` for counter deltas and
    mean seconds, ``<kind>_<key>_min`` / ``_max`` for seconds, ``<kind>_n`` and ``<kind>_dt``."""
    out: dict[str, float] = dict(p.derived)
    out["bottleneck"] = p.bottleneck
    for name, k in p.kinds.items():
        out[f"{name}_n"], out[f"{name}_dt"] = k.n, k.dt
        out.update({f"{name}_{c}": v for c, v in k.counts.items()})
        out.update({f"{name}_{c}": v for c, v in k.times.items()})
        out.update({f"{name}_{c}_min": v for c, v in k.times_min.items()})
        out.update({f"{name}_{c}_max": v for c, v in k.times_max.items()})
        out[f"{name}_t_remainder"] = k.remainder
    return out


def _share(k: KindProbe, key: str, label: str | None = None) -> str:
    v = k.remainder if key == "remainder" else k.times[key]
    s = f"{label or key} {v:6.1f}s {k.share(key):4.0%}"
    if k.n > 1 and key != "remainder" and k.times_max[key] - k.times_min[key] > 0.05 * max(k.total, 1e-9):
        s += f" ({k.times_min[key] / k.total:.0%}..{k.times_max[key] / k.total:.0%})"
    return s


def format_probe(p: Probe) -> str:
    d = p.derived
    lines = [f"window {p.t1 - p.t0:.1f}s: {d.get('states_per_s', 0):7.0f} states/s  {d.get('positions_per_s', 0):6.1f} pos/s  "
             f"{d.get('games_per_s', 0):5.2f} games/s  {d.get('requests_per_s', 0):6.0f} req/s  "
             f"{d.get('states_per_position', 0):4.0f} states/pos"]
    for name, k in p.kinds.items():
        parts = [f"total {k.total:5.1f}s"] + [_share(k, s, s[2:]) for s in k.sections]
        remainder = {"actor": "work", "trainer": "train", "replay": "other", "server": "other"}.get(name, "other")
        parts.append(_share(k, "remainder", remainder))
        parts += [f"{s[3:]} on {k.times[s]:5.1f}s {k.share(s):3.0%}" for s in k.states]
        lines.append(f"  {name:7s} (x{k.n}): " + " | ".join(parts))
        extra = ""
        if name == "server":
            extra = (f"batch {d.get('mean_batch', 0):5.1f}  rounds/s {d.get('rounds_per_s', 0):4.0f}  "
                     f"eval/round {d.get('eval_per_round_ms', 0):.2f} ms  empty takes/s {d.get('empty_takes_per_s', 0):4.0f}  "
                     f"reloads {k.counts.get('reloads', 0):.0f}  lag {d.get('server_lag_mean', 0):.2f} versions")
        elif name == "trainer":
            extra = (f"steps {k.counts.get('steps', 0) / k.n:.0f} ({d.get('steps_per_s', 0):.2f}/s)  "
                     f"{d.get('ms_per_step', 0):.1f} ms/step  batches {k.counts.get('batches', 0) / k.n:.0f} per rank  "
                     f"trained {d.get('trained_per_s', 0):.0f} samples/s")
        elif name == "replay":
            extra = (f"batches {k.counts.get('rounds', 0):.0f} ({d.get('ms_per_batch', 0):.2f} ms each)  "
                     f"ingested {k.counts.get('games_added', 0):.0f} games {k.counts.get('positions_added', 0):.0f} positions  "
                     f"buffer {d.get('buffer_positions', 0):.0f}  realized ratio {d.get('realized_ratio', 0):.2f}  "
                     f"sampled age {k.end.get('sampled_age_mean', 0):.1f}")
        if extra:
            lines.append(f"  {'':7s}       {extra}")
    if p.bottleneck:
        k = p.kinds[p.bottleneck]
        lines.append(f"  bottleneck: {p.bottleneck} ({k.idle_share:.0%} idle)")
    return "\n".join(lines)
