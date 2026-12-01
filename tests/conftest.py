"""Shared fixtures. ``ray_session``: one Ray session per test run for the Ray-path tests
(skipped without the ``ray`` extra). Ray reads ``RAY_ENABLE_UV_RUN_RUNTIME_ENV`` once, when it
is imported, so the uv-run worker hook is switched off here, before any test module imports
anything (see ``analysis/async_az/ray_bench.py`` for why)."""
import os

import pytest

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")


@pytest.fixture(scope="session")
def ray_session():
    ray = pytest.importorskip("ray")
    ray.init(include_dashboard=False, logging_level="ERROR")
    yield ray
    ray.shutdown()
