"""Shared fixtures. ``ray_session``: one Ray session per test run for the Ray-path tests
(skipped without the ``ray`` extra); the uv-run worker hook is switched off before Ray is
imported (see ``analysis/async_az/ray_bench.py``)."""
import os

import pytest


@pytest.fixture(scope="session")
def ray_session():
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    ray = pytest.importorskip("ray")
    ray.init(include_dashboard=False, logging_level="ERROR")
    yield ray
    ray.shutdown()
