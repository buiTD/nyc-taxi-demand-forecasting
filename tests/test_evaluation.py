"""Tests for rolling-origin splits and demand metrics."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from src.evaluation.metrics import bias, mae, rmse, wape
from src.evaluation.splitter import rolling_origin_split

START = datetime(2026, 7, 1)
END = datetime(2026, 10, 1)


def test_split_counts_back_from_end() -> None:
    split = rolling_origin_split(START, END)

    assert split.start == START
    assert split.heldout_start == datetime(2026, 9, 17)
    assert split.end == END
    assert len(split.folds) == 4

    expected = [
        datetime(2026, 8, 20),
        datetime(2026, 8, 27),
        datetime(2026, 9, 3),
        datetime(2026, 9, 10),
    ]
    for fold, eval_start in zip(split.folds, expected, strict=True):
        assert fold.train_start == START
        assert fold.train_end == eval_start
        assert fold.eval_start == eval_start
        assert fold.eval_end == eval_start + timedelta(days=7)

    assert split.folds[-1].eval_end == split.heldout_start


def test_three_folds_for_short_window() -> None:
    split = rolling_origin_split(START, datetime(2026, 9, 1), n_folds=3)

    assert split.heldout_start == datetime(2026, 8, 18)
    assert [fold.eval_start for fold in split.folds] == [
        datetime(2026, 7, 28),
        datetime(2026, 8, 4),
        datetime(2026, 8, 11),
    ]
    assert split.folds[-1].eval_end == split.heldout_start


def test_insufficient_history_raises() -> None:
    with pytest.raises(ValueError):
        rolling_origin_split(datetime(2026, 9, 1), END)


def test_invalid_split_args_raise() -> None:
    with pytest.raises(ValueError):
        rolling_origin_split(END, END)
    with pytest.raises(ValueError):
        rolling_origin_split(START, END, n_folds=0)


def test_metrics_clip_negative_predictions() -> None:
    y_true = np.array([1.0])
    y_pred = np.array([-5.0])

    assert wape(y_true, y_pred) == 1.0
    assert mae(y_true, y_pred) == 1.0
    assert bias(y_true, y_pred) == -1.0


def test_wape_zero_actual_is_nan() -> None:
    assert math.isnan(wape(np.array([0.0, 0.0]), np.array([1.0, 0.0])))


def test_metric_values() -> None:
    y_true = np.array([0.0, 2.0, 4.0])
    y_pred = np.array([-1.0, 1.0, 5.0])

    assert wape(y_true, y_pred) == pytest.approx(1 / 3)
    assert mae(y_true, y_pred) == pytest.approx(2 / 3)
    assert bias(y_true, y_pred) == pytest.approx(0.0)


def test_bias_sign() -> None:
    assert bias([1.0, 1.0], [3.0, 1.0]) == 1.0
    assert bias([1.0, 1.0], [0.0, 1.0]) == -0.5


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        wape([1.0], [1.0, 2.0])


def test_empty_metrics_are_nan() -> None:
    empty = np.array([])

    assert math.isnan(wape(empty, empty))
    assert math.isnan(mae(empty, empty))
    assert math.isnan(bias(empty, empty))


def test_exact_minimum_window_raises() -> None:
    with pytest.raises(ValueError):
        rolling_origin_split(datetime(2026, 8, 20), END)


def test_rmse_clips_and_values() -> None:
    assert rmse([3.0, 0.0], [-1.0, 4.0]) == pytest.approx(np.sqrt(12.5))
    assert math.isnan(rmse(np.array([]), np.array([])))
