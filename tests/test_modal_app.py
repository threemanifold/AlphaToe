"""``infra/modal_app.py`` is imported twice, at launch and in every container, and the container
matches a function's objects to the launch's by position: what differs between the two imports
must not change how many objects a function depends on."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

modal = pytest.importorskip("modal")


def test_secrets_count_is_the_same_locally_and_in_the_container(monkeypatch):
    spec = importlib.util.spec_from_file_location("modal_app", Path(__file__).parents[1] / "infra" / "modal_app.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    local = len(m._secrets())
    monkeypatch.setattr(modal, "is_local", lambda: False)
    assert len(m._secrets()) == local == 1
