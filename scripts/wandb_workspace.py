"""
The W&B workspace for the async runs, in code: a saved view of a project with the sections of
``async_az/wandb_sink.py`` in reading order, each chart on its own x-axis.

    uv run --extra wandb --with wandb-workspaces==0.4.13 python -m scripts.wandb_workspace --project alphazero
    ... --url <view>                                     # rebuild that view instead of saving a new one

(``wandb-workspaces`` is not in pyproject: its pins and SkyPilot's cannot be locked together; it
runs locally, once per project.)

    Overview        the card (one per segment) and the roles table                   open
    Arena           score and Elo difference per opponent kind, W/D/L, the yardsticks   open      x: arena_version
    Learning        losses, self-play game length and first-mover results              open      x: step
    Data            the replay window: size, ages, budget, totals                      open      x: step
    Throughput      states, positions, games, steps and samples per second, latencies   open      x: elapsed
    Balance and lag idle and busy shares per kind, how far behind the servers answer    open      x: elapsed
    Shape           process counts per segment                                         closed    x: step
    Raw: actor ...  every key of the probe per kind, the mean with the slowest and      closed    x: elapsed
                    fastest process dashed (keys read from the project's newest run)

A view is a starting point, not a contract: adjust it by hand in the UI; rerunning with ``--url``
replaces those adjustments.
"""
from __future__ import annotations

import argparse

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

from async_az.wandb_sink import KINDS, load_dotenv

W = 24                                                  # the grid's width
ARENA_KINDS = ("mcts", "reference", "self")


def _row(panels: list, h: int = 6, y: int = 0) -> list:
    """Lay ``panels`` out left to right in rows of up to three, each ``h`` high."""
    per = min(3, len(panels)) or 1
    for i, p in enumerate(panels):
        p.layout = wr.Layout(x=(i % per) * (W // per), y=y + (i // per) * h, w=W // per, h=h)
    return panels


def line(title: str, x: str, ys: list[str], **kw) -> wr.LinePlot:
    return wr.LinePlot(title=title, x=x, y=ys, **kw)


def overview() -> ws.Section:
    card = wr.MediaBrowser(title="overview", media_keys=["overview/card"], num_columns=1,
                           layout=wr.Layout(x=0, y=0, w=16, h=14))
    roles = wr.WeavePanelSummaryTable(table_name="overview/roles", layout=wr.Layout(x=16, y=0, w=8, h=14))
    return ws.Section(name="Overview", panels=[card, roles], is_open=True)


def arena() -> ws.Section:
    x = "arena_version"
    charts = _row([
        line("score (W - L) / games", x, [f"arena/{k}/score" for k in ARENA_KINDS], range_y=(-1, 1)),
        line("Elo difference", x, [f"arena/{k}/elo_diff" for k in ARENA_KINDS]),
        line("vs MCTS: W / D / L", x, ["arena/mcts/wins", "arena/mcts/draws", "arena/mcts/losses"],
             plot_type="pct-area"),
        line("MCTS budget (simulations)", x, ["arena/mcts/budget"]),
        line("vs itself: W / D / L", x, ["arena/self/wins", "arena/self/draws", "arena/self/losses"],
             plot_type="pct-area"),
        line("self gap (versions)", x, ["arena/self/gap"]),
    ])
    table = wr.WeavePanelSummaryTable(table_name="arena/table", layout=wr.Layout(x=0, y=12, w=W, h=10))
    return ws.Section(name="Arena", panels=charts + [table], is_open=True)


def learning() -> ws.Section:
    x = "step"
    return ws.Section(name="Learning", is_open=True, panels=_row([
        line("loss", x, ["learn/loss"]),
        line("policy loss", x, ["learn/loss_policy"]),
        line("value loss", x, ["learn/loss_value"]),
        line("self-play game length", x, ["selfplay/length"]),
        line("self-play: first mover W / D / L", x, ["selfplay/first_win", "selfplay/draw", "selfplay/first_loss"],
             plot_type="pct-area"),
    ]))


def data() -> ws.Section:
    x = "step"
    return ws.Section(name="Data", is_open=True, panels=_row([
        line("buffer positions", x, ["data/buffer_positions"]),
        line("buffer games", x, ["data/buffer_games"]),
        line("replay ratio (total)", x, ["data/replay_ratio_total"]),
        line("window age (versions)", x, ["data/window_age_mean", "data/window_age_max"]),
        line("sampled age (versions)", x, ["data/sampled_age_mean", "data/sampled_age_max"]),
        line("window versions", x, ["data/window_version_min", "data/window_version_max"]),
        line("samples owed", x, ["data/samples_owed"]),
        line("generation blocked", x, ["data/generation_blocked"]),
        line("totals: games", x, ["data/games_total"]),
        line("totals: positions", x, ["data/positions_total"]),
        line("totals: samples", x, ["data/samples_total"]),
    ]))


def throughput() -> ws.Section:
    x = "elapsed"
    return ws.Section(name="Throughput", is_open=True, panels=_row([
        line("states / s", x, ["perf/states_per_s"]),
        line("positions / s", x, ["perf/positions_per_s"]),
        line("games / s", x, ["perf/games_per_s"]),
        line("steps / s", x, ["perf/steps_per_s"]),
        line("trained samples / s", x, ["perf/trained_per_s"]),
        line("realized replay ratio", x, ["perf/realized_ratio"]),
        line("server batch (states / round)", x, ["perf/mean_batch"]),
        line("eval per round (ms)", x, ["perf/eval_per_round_ms"]),
        line("ms per step, ms per batch", x, ["perf/ms_per_step", "perf/ms_per_batch"]),
        line("requests / s", x, ["perf/requests_per_s"]),
        line("rounds / s, empty takes / s", x, ["perf/rounds_per_s", "perf/empty_takes_per_s"]),
        line("states per position", x, ["perf/states_per_position"]),
    ]))


def balance() -> ws.Section:
    x = "elapsed"
    return ws.Section(name="Balance and lag", is_open=True, panels=_row([
        line("idle share per kind", x, ["balance/actor_idle", "balance/server_idle", "balance/trainer_idle"],
             range_y=(0, 1)),
        line("server time", x, ["balance/server_eval", "balance/server_io", "balance/server_idle",
                                "balance/server_reload", "balance/server_version_lag_wait"], plot_type="stacked-area"),
        line("replay time", x, ["balance/replay_sample", "balance/replay_ingest", "balance/replay_braked"]),
        line("server lag: mean versions behind", x, ["lag/mean"]),
        line("server lag: time at 0 / 1 / 2 / 3+", x, ["lag/at_0", "lag/at_1", "lag/at_2", "lag/at_3_or_more"],
             plot_type="pct-area"),
    ]))


def shape() -> ws.Section:
    return ws.Section(name="Shape", panels=_row([
        line("processes", "step", ["shape/actors", "shape/servers", "shape/learners"]),
        line("GPUs", "step", ["shape/gpus"]),
    ]))


def raw(kind: str, keys: list[str]) -> ws.Section:
    """One chart per probe key of ``kind``: the mean, and the slowest and fastest process dashed."""
    names = sorted({k.split("/", 1)[1] for k in keys if k.startswith(f"{kind}/")})
    base = [n for n in names if not n.endswith(("_min", "_max"))]
    panels = []
    for n in base:
        ys = [f"{kind}/{n}"] + [f"{kind}/{n}{s}" for s in ("_max", "_min") if f"{n}{s}" in names]
        panels.append(line(n, "elapsed", ys, line_marks={y: "dashed" for y in ys[1:]} or None))
    return ws.Section(name=f"Raw: {kind}", panels=_row(panels, h=5))


def keys_of_newest_run(api: wandb.Api, path: str) -> list[str]:
    runs = api.runs(path, order="-created_at", per_page=5)
    for r in runs:
        keys = [k for k in r.summary.keys() if "/" in k]
        if keys:
            return keys
    return []


def build(entity: str, project: str, name: str, keys: list[str]) -> ws.Workspace:
    sections = [overview(), arena(), learning(), data(), throughput(), balance(), shape()]
    sections += [raw(k, keys) for k in KINDS if any(x.startswith(f"{k}/") for x in keys)]
    return ws.Workspace(entity=entity, project=project, name=name, sections=sections,
                        settings=ws.WorkspaceSettings(x_axis="step", max_runs=10, tooltip_number_of_runs="default"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", required=True)
    ap.add_argument("--entity", default=None, help="default: the API key's default entity")
    ap.add_argument("--name", default="AlphaZero", help="the view's name")
    ap.add_argument("--url", default=None, help="an existing view to rebuild instead of saving a new one")
    a = ap.parse_args(argv)
    load_dotenv()
    api = wandb.Api()
    entity = a.entity or api.default_entity
    keys = keys_of_newest_run(api, f"{entity}/{a.project}")
    if not keys:
        print(f"no logged keys in {entity}/{a.project} yet: the raw sections are left out")
    w = build(entity, a.project, a.name, keys)
    if a.url:
        old = ws.Workspace.from_url(a.url)
        old.sections, old.settings, old.name = w.sections, w.settings, a.name
        old.save()
        print(f"rebuilt {a.url}")
    else:
        w = w.save_as_new_view()
        print(f"saved view: {w.url}")


if __name__ == "__main__":
    main()
