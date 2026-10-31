"""The W&B sink: key mapping, Elo, provider detection and the overview card as pure functions; one
offline driver run with resume (no network, no account)."""
from __future__ import annotations

import json
import math

import pytest

from async_az import wandb_sink
from async_az.wandb_sink import (_role_rows, arena_keys, cycle_keys, detect_provider, elo_diff, env_info, git_env,
                                 gpu_count, load_dotenv, overview_html, perf_keys, wandb_env)


def test_cycle_keys_sections_and_totals():
    row = {"version": 7, "step": 700, "elapsed": 12.5, "t0": 1.0, "t1": 2.0, "loss": 1.2, "loss_policy": 1.0,
           "loss_value": 0.2, "positions": 900, "games_added": 40, "positions_generated": 1000, "samples_consumed": 4000,
           "sampled_age_mean": 1.5, "selfplay_length": 7.5, "selfplay_first_win": 0.4, "selfplay_games": 40,
           "trainer_version": 7, "something_new": 3, "label": "x"}
    d = cycle_keys(row)
    assert d["step"] == 700 and d["version"] == 7 and d["elapsed"] == 12.5
    assert d["learn/loss"] == 1.2 and d["data/buffer_positions"] == 900 and d["data/games_total"] == 40
    assert d["data/replay_ratio_total"] == 4.0 and d["selfplay/length"] == 7.5 and d["selfplay/first_win"] == 0.4
    assert d["data/something_new"] == 3                       # unknown numbers are kept, not lost
    assert not {"t0", "t1", "data/trainer_version", "label", "data/label"} & set(d)


def test_perf_keys_sections():
    row = {"elapsed": 60.0, "t0": 0, "t1": 1, "version": 3, "step": 30, "bottleneck": "server", "states_per_s": 5e4,
           "actor_idle": 0.1, "server_eval": 0.6, "server_lag_mean": 0.02, "server_lag3": 0.0, "actor_t_wait": 1.5,
           "server_t_eval_max": 2.0, "replay_n": 1, "buffer_positions": 10}
    d = perf_keys(row)
    assert d == {"elapsed": 60.0, "perf/states_per_s": 5e4, "balance/actor_idle": 0.1, "balance/server_eval": 0.6,
                 "lag/mean": 0.02, "lag/at_3_or_more": 0.0, "actor/t_wait": 1.5, "server/t_eval_max": 2.0,
                 "replay/n": 1}


def test_arena_keys_and_elo():
    assert elo_diff(0.0, 40) == 0.0 and math.isclose(elo_diff(0.5, 40), 400 * math.log10(3))
    assert elo_diff(1.0, 40) == elo_diff(0.975, 40) and math.isclose(elo_diff(-1.0, 40), -elo_diff(1.0, 40))   # clipped
    d = arena_keys({"kind": "mcts", "version": 50, "opponent": 800, "games": 40, "wins": 30, "draws": 2, "losses": 8,
                    "score": 0.55})
    assert d["arena_version"] == 50 and d["arena/mcts/score"] == 0.55 and d["arena/mcts/budget"] == 800
    assert d["arena/mcts/wins"] == 0.75 and math.isclose(d["arena/mcts/elo_diff"], elo_diff(0.55, 40))
    d = arena_keys({"kind": "self", "version": 500, "opponent": 200, "games": 40, "wins": 20, "draws": 0,
                    "losses": 20, "score": 0.0})
    assert d["arena/self/gap"] == 300 and d["arena/self/elo_diff"] == 0.0
    d = arena_keys({"kind": "reference", "version": 9, "opponent": "x/v1.pt", "games": 4, "wins": 1, "draws": 1,
                    "losses": 2, "score": -0.25})
    assert "arena/reference/budget" not in d and d["arena/reference/losses"] == 0.5


def test_detect_provider(monkeypatch):
    for k in ("MODAL_TASK_ID", "RUNPOD_POD_ID", "SKYPILOT_CLUSTER_INFO", "SKYPILOT_TASK_ID"):
        monkeypatch.delenv(k, raising=False)
    assert detect_provider() == "local"
    monkeypatch.setenv("SKYPILOT_CLUSTER_INFO", json.dumps({"cloud": "Nebius", "region": "eu-north1"}))
    assert detect_provider() == "skypilot/nebius"
    monkeypatch.setenv("RUNPOD_POD_ID", "abc")
    assert detect_provider() == "runpod"
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    assert detect_provider() == "modal"


def test_load_dotenv_exports_only_unset_wandb_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_ENTITY", "kept")
    monkeypatch.delenv("OTHER_SECRET", raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER_SECRET=1\nWANDB_API_KEY='abc'\nWANDB_ENTITY=replaced\n# WANDB_X=1\n")
    load_dotenv(env)
    import os
    assert os.environ["WANDB_API_KEY"] == "abc" and os.environ["WANDB_ENTITY"] == "kept"
    assert "OTHER_SECRET" not in os.environ and "WANDB_X" not in os.environ


def test_wandb_env_forwards_only_set_wandb_keys(tmp_path, monkeypatch):
    for k in [k for k in __import__("os").environ if k.startswith("WANDB_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("WANDB_ENTITY", "")                       # empty: not forwarded
    env = tmp_path / ".env"
    env.write_text("RUNPOD_API_KEY=no\nWANDB_API_KEY=k\n")
    monkeypatch.setattr(wandb_sink, "load_dotenv", lambda: load_dotenv(env))
    assert wandb_env() == {"WANDB_API_KEY": "k"}


def test_provenance_from_env_without_git(monkeypatch):
    assert git_env()["AZ_GIT_COMMIT"]                            # this checkout
    monkeypatch.setattr(wandb_sink, "_git", lambda *a: None)    # Modal, SkyPilot: no .git
    for k in ("AZ_GIT_COMMIT", "AZ_GIT_BRANCH", "AZ_GIT_DIRTY"):
        monkeypatch.delenv(k, raising=False)
    assert git_env() == {}
    e = env_info()
    assert e["commit"] is None and e["dirty"] is None and e["branch"] is None
    monkeypatch.setenv("AZ_GIT_COMMIT", "")                      # the SkyPilot default when not passed
    assert env_info()["commit"] is None
    monkeypatch.setenv("AZ_GIT_COMMIT", "abc1234")
    monkeypatch.setenv("AZ_GIT_DIRTY", "1")
    e = env_info()
    assert e["commit"] == "abc1234" and e["dirty"] is True


def test_gpu_count_counts_physical_gpus():
    roles = [{"role": "learner", "id": 0, "host": "a", "device": "cuda:0", "gpu": "GPU-1"},
             {"role": "server", "id": 0, "host": "a", "device": "cuda:0", "gpu": "GPU-1"},     # shares the learner's
             {"role": "server", "id": 1, "host": "a", "device": "cuda:0", "gpu": "GPU-2"},     # Ray: its own cuda:0
             {"role": "server", "id": 2, "host": "b", "device": "cuda:0"},                    # no uuid: host and device
             {"role": "actor", "id": 0, "host": "a"}, {"role": "replay", "id": 0, "host": "a", "device": "cpu"}]
    assert gpu_count(roles) == 3 and gpu_count(roles[4:]) == 0


def test_overview_card_groups_roles():
    roles = [{"role": "actor", "id": i, "host": "h1"} for i in range(4)] + [
        {"role": "server", "id": 0, "host": "h1", "device": "cuda", "device_name": "NVIDIA L4"},
        {"role": "server", "id": 1, "host": "h2", "device": "cuda", "device_name": "NVIDIA L4"},
        {"role": "learner", "id": 0, "host": "h1", "device": "mps", "device_name": "Apple MPS"},
        {"role": "actor", "id": 6, "host": "h1"}]
    rows = _role_rows(roles)
    assert [r["role"] for r in rows] == ["learner", "server", "server", "actor"]
    assert rows[-1]["ids"] == "0,1,2,3,6" and rows[-1]["n"] == 5 and rows[1]["ids"] == "0"
    cfg = {"game": "othello6", "arch": "resnet", "window_games": 5000, "publish_every": 50, "actors": 6,
           "games": 96, "groups": 2, "servers": 2, "learners": 1}
    page = overview_html(cfg, {"describe": "resnet 4x64ch rms", "n_params": 123456, "segment": 1,
                               "resumed_version": 40}, roles, {"provider": "runpod", "commit": "abc1234", "dirty": True})
    assert "resnet 4x64ch rms" in page and "123,456" in page and "NVIDIA L4" in page and "resumed at v40" in page
    assert "abc1234 (dirty)" in page and "chip cuda" in page and "<script" not in page


def test_driver_logs_offline_and_resumes_the_same_run(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    from async_az.async_loop import AsyncConfig, train_async
    from async_az.tracking import TrackingConfig
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    run = tmp_path / "run"
    base = dict(game="tictactoe", n_simulations=10, hidden=16, n_layers=1, batch_size=16, window_games=60,
                replay_ratio=2.0, min_positions=50, publish_every=10, actors=2, servers=1, games=4, groups=2,
                report_every=0.2, out_dir=str(run))
    tracking = TrackingConfig(perf_every=0.5, perf_window=1.0, wandb_project="az-test")
    train_async(AsyncConfig(**base, total_steps=40, ckpt_every=4), verbose=False, tracking=tracking)
    run_id = (run / "wandb_id.txt").read_text().strip()
    first = sorted((run / "wandb").glob(f"offline-run-*-{run_id}"))
    assert len(first) == 1 and any(first[0].glob("*.wandb"))
    train_async(AsyncConfig(**base, total_steps=60, ckpt_every=100, resume=True), verbose=False, tracking=tracking)
    assert (run / "wandb_id.txt").read_text().strip() == run_id                  # the same W&B run continues
    assert len(sorted((run / "wandb").glob(f"offline-run-*-{run_id}"))) == 2     # one local directory per segment
    train_async(AsyncConfig(**base, total_steps=20, fresh=True), verbose=False, tracking=tracking)
    assert (run / "wandb_id.txt").read_text().strip() != run_id                  # fresh: a new W&B run
