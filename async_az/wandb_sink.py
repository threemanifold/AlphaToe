"""
Weights & Biases as a ``Sink`` of the driver's streams (``tracking.py``). Only the driver logs:
nothing in the actors, servers or learners knows about W&B, so it works the same on every runtime
and every provider (it needs ``WANDB_API_KEY`` and the network; without a key it logs offline into
the run directory, to ``wandb sync`` later).

Panel sections, by key prefix, and the x-axis of each (W&B's own ``_step`` is never plotted):

    learn/     losses                                                   step
    data/      what the learners train on: window, ages, budget, totals step
    selfplay/  game length, the first mover's results                  step
    shape/     process counts (they may change across resumed segments) step
    arena/     score, W/D/L and Elo difference per opponent kind        arena_version
    perf/      throughput and latency headlines                         elapsed
    balance/   idle and busy shares per process kind                    elapsed
    lag/       how far behind the servers answer                        elapsed
    actor/ server/ trainer/ replay/   the raw probe per kind            elapsed

``overview`` is an HTML card per segment (network, where every role runs, provider, commit,
the main knobs); the same facts are in the run's config and summary for filtering and
comparing runs.

Resume: the run id is kept in ``<run>/wandb_id.txt`` and the resumed segment continues the same
W&B run; the versions between the checkpoint and the crash are logged again with the same
``step``: both timelines are kept in the history, but a chart draws one line through their mean
(rewind, ``resume_from``, would drop the dead one; it is a W&B preview feature, enabled per
account by support). ``fresh`` starts a new W&B run.

Logging never stops training: an error disables the sink with one warning.

Providers: the key comes from the environment, or locally from the repo's ``.env`` (only its
``WANDB_*`` lines). Each launcher forwards it, with the ``AZ_GIT_*`` provenance where the source
travels without ``.git``: ``infra/modal_app.py`` as a Modal secret, ``infra/runpod_pod.py`` in a
file the job sources, SkyPilot with ``--secret WANDB_API_KEY``. ``WANDB_DIR`` moves W&B's local
files out of the run directory (a bucket mount is a poor place for its append-only log).
"""
from __future__ import annotations

import html
import json
import math
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

ID_FILE = "wandb_id.txt"
ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- key mapping
X_KEYS = ("step", "version", "elapsed")
CYCLE_KEYS = {
    "loss": "learn/loss", "loss_policy": "learn/loss_policy", "loss_value": "learn/loss_value",
    "positions": "data/buffer_positions", "games": "data/buffer_games",
    "games_added": "data/games_total", "positions_generated": "data/positions_total",
    "samples_consumed": "data/samples_total", "samples_owed": "data/samples_owed",
    "generation_blocked": "data/generation_blocked",
    "window_age_mean": "data/window_age_mean", "window_age_max": "data/window_age_max",
    "window_version_min": "data/window_version_min", "window_version_max": "data/window_version_max",
    "sampled_age_mean": "data/sampled_age_mean", "sampled_age_max": "data/sampled_age_max",
    "selfplay_length": "selfplay/length", "selfplay_first_win": "selfplay/first_win",
    "selfplay_draw": "selfplay/draw", "selfplay_first_loss": "selfplay/first_loss",
}
CYCLE_SKIP = {"t0", "t1", "positions_added", "trainer_version", "selfplay_games"}
PERF_KEYS = {
    **{k: f"perf/{k}" for k in ("states_per_s", "positions_per_s", "games_per_s", "requests_per_s",
                                "states_per_position", "steps_per_s", "trained_per_s", "ms_per_step", "mean_batch",
                                "rounds_per_s", "eval_per_round_ms", "empty_takes_per_s", "ms_per_batch",
                                "realized_ratio")},
    **{k: f"balance/{k}" for k in ("actor_idle", "server_idle", "trainer_idle", "server_eval", "server_io",
                                   "server_reload", "server_version_lag_wait", "replay_sample", "replay_ingest",
                                   "replay_braked")},
    "server_lag_mean": "lag/mean", "server_lag0": "lag/at_0", "server_lag1": "lag/at_1",
    "server_lag2": "lag/at_2", "server_lag3": "lag/at_3_or_more",
}
PERF_SKIP = {"t0", "t1", "version", "step", "bottleneck", "buffer_positions"}
KINDS = ("actor", "server", "trainer", "replay")
SECTIONS_STEP = ("learn", "data", "selfplay", "shape")
SECTIONS_ELAPSED = ("perf", "balance", "lag") + KINDS


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def cycle_keys(row: dict) -> dict:
    """A version row in W&B keys; unknown numeric keys go to ``data/``."""
    out = {k: row[k] for k in X_KEYS if k in row}
    for k, v in row.items():
        if k in X_KEYS or k in CYCLE_SKIP or not _number(v):
            continue
        out[CYCLE_KEYS.get(k, f"data/{k}")] = v
    if row.get("positions_generated"):
        out["data/replay_ratio_total"] = row["samples_consumed"] / row["positions_generated"]
    return out


def perf_keys(row: dict) -> dict:
    """A perf row in W&B keys: the named headlines and shares, then ``<kind>_<key>`` as ``<kind>/<key>``."""
    out = {"elapsed": row["elapsed"]}
    for k, v in row.items():
        if k == "elapsed" or k in PERF_SKIP or not _number(v):
            continue
        if k in PERF_KEYS:
            out[PERF_KEYS[k]] = v
        else:
            kind, _, rest = k.partition("_")
            out[f"{kind}/{rest}" if kind in KINDS and rest else f"perf/{k}"] = v
    return out


def elo_diff(score: float, games: int) -> float:
    """The Elo difference that expects ``score`` = (W - L) / games, clipped half a game from the ends."""
    edge = 1.0 - 1.0 / max(games, 1)
    s = max(-edge, min(edge, score))
    return 400.0 * math.log10((1 + s) / (1 - s))


def arena_keys(row: dict) -> dict:
    kind = row["kind"]
    out = {"arena_version": row["version"], f"arena/{kind}/score": row["score"],
           f"arena/{kind}/elo_diff": elo_diff(row["score"], row["games"]),
           **{f"arena/{kind}/{k}": row[k] / row["games"] for k in ("wins", "draws", "losses")}}
    if kind == "mcts":
        out["arena/mcts/budget"] = row["opponent"]           # the yardstick moves: read the score with it
    elif kind == "self":
        out["arena/self/gap"] = row["version"] - row["opponent"]
    return out


# --------------------------------------------------------------------------- environment
def detect_provider() -> str:
    """Where this driver runs, from the environment each platform sets."""
    if os.environ.get("MODAL_TASK_ID"):
        return "modal"
    if os.environ.get("RUNPOD_POD_ID"):
        return "runpod"
    info = os.environ.get("SKYPILOT_CLUSTER_INFO")
    if info:
        try:
            return f"skypilot/{json.loads(info).get('cloud', '?')}".lower()
        except ValueError:
            return "skypilot"
    if os.environ.get("SKYPILOT_TASK_ID"):
        return "skypilot"
    return "local"


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()
    except Exception:
        return None


def git_env() -> dict[str, str]:
    """The checkout's commit, branch and dirty flag as ``AZ_GIT_*`` variables, for a launcher to
    forward: Modal and SkyPilot ship the source without ``.git``."""
    sha = _git("rev-parse", "--short", "HEAD")
    if sha is None:
        return {}
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"AZ_GIT_COMMIT": sha, "AZ_GIT_BRANCH": _git("rev-parse", "--abbrev-ref", "HEAD") or "",
            "AZ_GIT_DIRTY": "1" if dirty else "0"}


def env_info() -> dict:
    import torch
    git = git_env() or {k: v for k, v in os.environ.items() if k.startswith("AZ_GIT_")}
    dirty = git.get("AZ_GIT_DIRTY")
    return {"provider": detect_provider(), "host": socket.gethostname(), "commit": git.get("AZ_GIT_COMMIT") or None,
            "dirty": dirty == "1" if dirty else None, "branch": git.get("AZ_GIT_BRANCH") or None,
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(terse=True)}


def load_dotenv(path: Path = ROOT / ".env", prefix: str = "WANDB_") -> None:
    """Export ``prefix``-ed variables from a local ``.env`` that the environment does not set
    already (the key on a laptop; on a provider the key arrives as an environment variable)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip().startswith(prefix) and not k.strip().startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def wandb_env() -> dict[str, str]:
    """The ``WANDB_*`` variables a launcher forwards to a remote run: the environment's, then the
    local ``.env``'s (never the rest of ``.env``)."""
    load_dotenv()
    return {k: v for k, v in os.environ.items() if k.startswith("WANDB_") and v}


def has_api_key() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc = Path.home() / ".netrc"
    return netrc.exists() and "api.wandb.ai" in netrc.read_text()


# --------------------------------------------------------------------------- overview card
def gpu_count(roles: list[dict]) -> int:
    """Distinct physical GPUs among the roles: by UUID, since a learner and a server may share one
    and under Ray every process calls its own GPU ``cuda:0``."""
    return len({r.get("gpu") or (r.get("host"), r.get("device")) for r in roles
                if str(r.get("device", "")).startswith("cuda")})



def _role_rows(roles: list[dict]) -> list[dict]:
    """Roles grouped by (role, host, device): ``actor 0-11 on host-a, cpu``."""
    groups: dict[tuple, list[int]] = {}
    for r in roles:
        groups.setdefault((r["role"], r.get("host"), r.get("device"), r.get("device_name")), []).append(r["id"])
    order = {k: i for i, k in enumerate(("learner", "server", "replay", "actor", "arena"))}
    rows = []
    for (role, host, device, name), ids in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[1])):
        ids = sorted(ids)
        span = str(ids[0]) if len(ids) == 1 else (f"{ids[0]}-{ids[-1]}" if ids == list(range(ids[0], ids[-1] + 1))
                                                   else ",".join(map(str, ids)))
        rows.append({"role": role, "ids": span, "n": len(ids), "host": host, "device": device, "device_name": name})
    return rows


def overview_html(cfg: dict, info: dict, roles: list[dict], env: dict) -> str:
    """One self-contained card: what this run is and where every part of it runs."""
    e = html.escape

    def kv(items) -> str:
        return "".join(f"<div class='k'>{e(str(k))}</div><div class='v'>{e(str(v))}</div>" for k, v in items)

    def chip(device) -> str:
        kind = (device or "").split(":")[0] or "none"
        return f"<span class='chip {e(kind)}'>{e(device or '-')}</span>"

    role_rows = "".join(
        f"<tr><td>{e(r['role'])}</td><td class='num'>{e(r['ids'])}</td><td>{e(str(r['host']))}</td>"
        f"<td>{chip(r['device']) if r['device'] else ''}</td><td>{e(r['device_name'] or '')}</td></tr>"
        for r in _role_rows(roles))
    gpus = sorted({r.get("device_name") for r in roles if str(r.get("device", "")).startswith("cuda")} - {None})
    seg = info.get("segment", 0)
    title = f"{cfg.get('game')} · {info.get('describe', cfg.get('arch'))}"
    sub = (f"segment {seg}" + (f" · resumed at v{info['resumed_version']}" if info.get("resumed_version") is not None else "")
           + f" · {env.get('provider')} · {time.strftime('%Y-%m-%d %H:%M')}")
    net = [("parameters", f"{info.get('n_params', 0):,}"), ("architecture", info.get("describe")),
           ("bf16", cfg.get("bf16")), ("batch", cfg.get("batch_size")), ("lr", cfg.get("lr"))]
    search = [("simulations", cfg.get("n_simulations")), ("c", cfg.get("c")),
              ("dirichlet", f"α {cfg.get('dirichlet_alpha')} ε {cfg.get('dirichlet_eps')}"),
              ("temperature moves", cfg.get("temperature_moves")), ("window", f"{cfg.get('window_games'):,} games"),
              ("replay ratio", cfg.get("replay_ratio")), ("publish every", f"{cfg.get('publish_every')} steps")]
    system = [("runtime", cfg.get("runtime")), ("transport", cfg.get("transport")),
              ("actors", f"{cfg.get('actors')} × G{cfg.get('games')} K{cfg.get('groups')}"),
              ("servers", cfg.get("servers")), ("learners", f"{cfg.get('learners')} ({cfg.get('strategy') or 'auto'})"),
              ("GPUs", ", ".join(gpus) or "none")]
    code = [("commit", f"{env.get('commit')}{' (dirty)' if env.get('dirty') else ''}"), ("branch", env.get("branch")),
            ("host", env.get("host")), ("torch", f"{env.get('torch')} cuda {env.get('cuda')}"), ("python", env.get("python"))]
    return f"""<div class="az">
<style>
.az {{ font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1f2328; padding: 4px 2px; }}
.az h1 {{ font-size: 17px; margin: 0; font-weight: 600; }}
.az .sub {{ color: #656d76; margin: 2px 0 12px; }}
.az .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 12px; }}
.az .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 8px 10px; }}
.az .card h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: #656d76; margin: 0 0 6px; }}
.az .kv {{ display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; }}
.az .k {{ color: #656d76; }} .az .v {{ font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}
.az table {{ border-collapse: collapse; width: 100%; }}
.az th, .az td {{ text-align: left; padding: 4px 8px; border-bottom: 1px solid #eaeef2; }}
.az th {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: #656d76; font-weight: 600; }}
.az td.num {{ font-variant-numeric: tabular-nums; }}
.az .chip {{ display: inline-block; padding: 0 7px; border-radius: 10px; font-size: 12px; font-weight: 600; }}
.az .chip.cuda {{ background: #dafbe1; color: #116329; }} .az .chip.mps {{ background: #ddf4ff; color: #0550ae; }}
.az .chip.cpu {{ background: #eaeef2; color: #424a53; }}
</style>
<h1>{e(title)}</h1><div class="sub">{e(sub)}</div>
<div class="grid">
<div class="card"><h2>Network</h2><div class="kv">{kv(net)}</div></div>
<div class="card"><h2>Search and data</h2><div class="kv">{kv(search)}</div></div>
<div class="card"><h2>System</h2><div class="kv">{kv(system)}</div></div>
<div class="card"><h2>Code</h2><div class="kv">{kv(code)}</div></div>
</div>
<div class="card"><h2>Roles</h2><table><tr><th>role</th><th>ids</th><th>host</th><th>device</th><th>name</th></tr>{role_rows}</table></div>
</div>"""


# --------------------------------------------------------------------------- the sink
class WandbSink:
    """See the module docstring. ``cfg`` is the run's ``AsyncConfig`` as a dict, ``out_dir`` its
    directory (the id file and W&B's own files live there), ``resume`` the ``Resume`` or ``None``."""

    def __init__(self, cfg: dict, tracking, out_dir: Path | None, resume=None, expected_roles: int = 0):
        import wandb
        self.wandb = wandb
        self.cfg, self.out_dir, self.expected = cfg, Path(out_dir) if out_dir else None, expected_roles
        self.segment = 0 if resume is None else resume.resumes + 1
        self.resumed_version = None if resume is None else resume.version
        self.roles: list[dict] = []
        self.info: dict = {}
        self.env = env_info()
        self._card_logged = False
        self._dead = False
        run_id = None
        id_file = self.out_dir / ID_FILE if self.out_dir else None
        if resume is not None and id_file is not None and id_file.exists():
            run_id = id_file.read_text().strip()
        mode = os.environ.get("WANDB_MODE") or ("online" if has_api_key() else "offline")
        if mode == "offline" and not os.environ.get("WANDB_MODE"):
            print("[wandb] no API key (WANDB_API_KEY or ~/.netrc): logging offline; `wandb sync` the run's wandb/ later",
                  flush=True)
        name = self.out_dir.name if self.out_dir else None
        tags = [cfg.get("game"), cfg.get("arch"), self.env["provider"], cfg.get("runtime"), *tracking.wandb_tags]
        kwargs = dict(project=tracking.wandb_project, entity=tracking.wandb_entity, name=name, id=run_id,
                      resume="allow" if run_id else None, group=tracking.wandb_group or cfg.get("game"),
                      tags=sorted({t for t in tags if t}), job_type="train", allow_val_change=True,
                      config={**cfg, "env": self.env, "tracking": {k: v for k, v in vars(tracking).items()
                                                                   if not k.startswith("wandb")}},
                      dir=os.environ.get("WANDB_DIR") or (str(self.out_dir) if self.out_dir else None),
                      settings=wandb.Settings(init_timeout=120, quiet=True))
        try:
            self.run = wandb.init(mode=mode, **kwargs)
        except Exception as ex:                  # no network at start: offline, to sync later
            if mode == "offline":
                raise
            print(f"[wandb] online init failed ({ex}); logging offline", flush=True)
            self.run = wandb.init(mode="offline", **kwargs)
        if id_file is not None:
            id_file.write_text(self.run.id)
        for x in ("step", "elapsed", "arena_version"):
            self.run.define_metric(x, hidden=True)
        for sec in SECTIONS_STEP:
            self.run.define_metric(f"{sec}/*", step_metric="step")
        for sec in SECTIONS_ELAPSED:
            self.run.define_metric(f"{sec}/*", step_metric="elapsed")
        self.run.define_metric("arena/*", step_metric="arena_version")
        self.arena_table = wandb.Table(columns=["version", "kind", "opponent", "games", "wins", "draws", "losses",
                                                "score", "elo_diff", "seconds", "time"], log_mode="INCREMENTAL")

    def _guard(self, fn, *args) -> None:
        if self._dead:
            return
        try:
            fn(*args)
        except Exception as ex:
            self._dead = True
            print(f"[wandb] logging disabled after an error: {ex!r}", flush=True)

    # ------------------------------------------------------------------ streams
    def start(self, info: dict) -> None:
        self._guard(self._start, info)

    def _start(self, info: dict) -> None:
        self.info = {**info, "segment": self.segment, "resumed_version": self.resumed_version}
        self.run.summary.update({"env/describe": info.get("describe"), "env/n_params": info.get("n_params"),
                                 "env/provider": self.env["provider"], "env/segments": self.segment + 1})

    def hello(self, role: dict) -> None:
        self._guard(self._hello, role)

    def _hello(self, role: dict) -> None:
        self.roles.append(role)
        if not self._card_logged and len(self.roles) >= self.expected:
            self._log_overview()

    def _log_overview(self) -> None:
        self._card_logged = True
        rows = _role_rows(self.roles)
        gpus = [r for r in self.roles if str(r.get("device", "")).startswith("cuda")]
        self.run.summary.update({"env/gpus": gpu_count(self.roles), "env/gpu_names": sorted({r.get("device_name") for r in gpus}),
                                 "env/hosts": len({r.get("host") for r in self.roles})})
        table = self.wandb.Table(columns=["segment", "role", "ids", "n", "host", "device", "device_name"],
                                 data=[[self.segment, r["role"], r["ids"], r["n"], r["host"], r["device"],
                                        r["device_name"]] for r in rows])
        self.run.log({"overview/card": self.wandb.Html(overview_html(self.cfg, self.info, self.roles, self.env)),
                      "overview/roles": table})

    def cycle(self, row: dict) -> None:
        self._guard(self._cycle, row)

    def _cycle(self, row: dict) -> None:
        d = cycle_keys(row)
        d.update({"shape/actors": self.cfg.get("actors"), "shape/servers": self.cfg.get("servers"),
                  "shape/learners": self.cfg.get("learners"),
                  "shape/gpus": gpu_count(self.roles)})
        self.run.log(d)

    def perf(self, row: dict) -> None:
        self._guard(lambda r: self.run.log(perf_keys(r)), row)

    def arena(self, row: dict) -> None:
        self._guard(self._arena, row)

    def _arena(self, row: dict) -> None:
        self.arena_table.add_data(row["version"], row["kind"], str(row["opponent"]), row["games"], row["wins"],
                                  row["draws"], row["losses"], row["score"], elo_diff(row["score"], row["games"]),
                                  row.get("seconds"), row.get("time"))
        self.run.log({**arena_keys(row), "arena/table": self.arena_table})

    def close(self) -> None:
        if not self._dead:
            if not self._card_logged and self.roles:
                self._guard(self._log_overview)
            self._guard(self._upload_logs)
        try:
            self.run.finish()
        except Exception as ex:
            print(f"[wandb] finish failed: {ex!r}", flush=True)

    def _upload_logs(self) -> None:
        """The run's JSON-lines files as one artifact per segment (``snapshots.jsonl`` is the raw
        material for any other probe window)."""
        if self.out_dir is None:
            return
        files = [self.out_dir / n for n in ("snapshots.jsonl", "metrics.jsonl", "perf.jsonl", "arena.jsonl",
                                             "roles.jsonl", "config.json")]
        art = self.wandb.Artifact(f"{self.run.id}-logs", type="run-logs",
                                  metadata={"segment": self.segment, "resumed_version": self.resumed_version})
        for f in files:
            if f.exists():
                art.add_file(str(f))
        self.run.log_artifact(art, aliases=["latest", f"segment-{self.segment}"])
