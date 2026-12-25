"""Tests for the learning-curve protocol and fixed-round training."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from src.evaluation.learning_curve import (
    learning_curve_weeks,
    max_full_weeks,
    train_window,
)
from src.models.lgbm_model import LGBMForecaster

CLEAN_START = datetime(2026, 7, 8)
EVAL_START = datetime(2026, 9, 10)


def test_max_full_weeks() -> None:
    assert max_full_weeks(CLEAN_START, EVAL_START) == 9


def test_learning_curve_weeks_includes_kmax() -> None:
    assert learning_curve_weeks(CLEAN_START, EVAL_START) == [2, 3, 4, 6, 9]


def test_learning_curve_weeks_caps_at_kmax() -> None:
    assert learning_curve_weeks(datetime(2026, 8, 25), EVAL_START) == [2]


def test_train_window() -> None:
    start, end = train_window(EVAL_START, 2)
    assert start == datetime(2026, 8, 27)
    assert end == EVAL_START


def test_fixed_rounds_without_early_stopping() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=120)

    model = LGBMForecaster(num_boost_round=15, early_stopping_rounds=0).fit(X, y)

    assert model.best_iteration_ == 15
