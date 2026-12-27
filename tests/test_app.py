"""Lightweight Streamlit UI smoke test.

Runs the real app through ``AppTest`` and selects every tab. It is skipped when
no specimen images are available, because the app stops early without them.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from midogcx.config import load_config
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


@pytest.mark.skipif(_data_root() is None, reason="MIDOG_DATA_ROOT is not set or missing")
def test_inference_mode_clears_cached_prediction_and_sets_stride():
    cfg = load_config()
    full_stride = int(cfg["inference"]["stride"])

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.session_state["pred"] = (np.zeros((0, 2)), np.array([], dtype=float))
    at.run()
    assert not at.exception, at.exception
    assert "pred" in at.session_state
    assert at.session_state["stride"] == 1024

    mode_box = next(
        box for box in at.sidebar.selectbox if box.label == "Inference mode"
    )
    mode_box.set_value("Full accuracy")
    at.run()
    assert not at.exception, at.exception
    assert "pred" not in at.session_state
    assert at.session_state["stride"] == full_stride

    mode_box = next(
        box for box in at.sidebar.selectbox if box.label == "Inference mode"
    )
    mode_box.set_value("Fast preview")
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["stride"] == 1024