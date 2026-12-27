"""Lightweight Streamlit UI smoke test.

Runs the real app through ``AppTest`` and selects every tab. It is skipped when
no specimen images are available, because the app stops early without them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "frontend" / "app.py"
DATA_ROOT_ENV = "MIDOG_DATA_ROOT"


def _data_root() -> Path | None:
    value = os.environ.get(DATA_ROOT_ENV)
    if not value:
        return None
    path = Path(value)
    return path if path.exists() else None


@pytest.mark.skipif(_data_root() is None, reason="MIDOG_DATA_ROOT is not set or missing")
def test_app_opens_every_tab_without_error():
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, at.exception

    for tab in at.tabs:
        tab.run()
        assert not at.exception, (tab.label, at.exception)