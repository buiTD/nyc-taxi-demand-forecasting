"""Leakage tests for horizon-aware evaluation and baselines."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.evaluation.splitter import rolling_origin_split
from src.models.baselines import historical_average, seasonal_naive

START = datetime(2026, 7, 1)
END = datetime(2026, 10, 1)


def _grid(hours: int) -> pd.DataFrame:
    timestamps = pd.date_range(START, periods=hours, freq="h")
    return pd.DataFrame(
        {"zone_id": 1, "ts": timestamps, "y": np.arange(hours, dtype=float)}
    )


@pytest.mark.parametrize("lag_hours", [1, 24, 168])
def test_future_mutation_does_not_change_seasonal_prediction(lag_hours: int) -> None:
    grid = _grid(200)
    target_ts = START + timedelta(hours=168)
    targets = pd.DataFrame([{"zone_id": 1, "ts": target_ts, "y": 0.0}])
    source_ts = target_ts - timedelta(hours=lag_hours)
    expected = float(grid.loc[grid["ts"] == source_ts, "y"].iloc[0])

    assert seasonal_naive(grid, targets, lag_hours)[0] == expected

    mutated = grid.copy()
    mutated.loc[mutated["ts"] >= target_ts, "y"] = 999.0
    assert seasonal_naive(mutated, targets, lag_hours)[0] == expected


def test_zero_lag_is_rejected() -> None:
    grid = _grid(2)
    targets = grid.iloc[[-1]].copy()

    with pytest.raises(ValueError):
        seasonal_naive(grid, targets, lag_hours=0)


def test_historical_average_ignores_target_actuals() -> None:
    timestamps = pd.date_range(START, periods=14 * 24, freq="h")
    train = pd.DataFrame(
        [
            {"zone_id": 1, "ts": ts, "y": float(ts.hour + 100 * ts.day_of_week)}
            for ts in timestamps
        ]
    )
    targets = pd.DataFrame(
        [
            {"zone_id": 1, "ts": ts, "y": 0.0}
            for ts in pd.date_range(START + timedelta(days=14), periods=24, freq="h")
        ]
    )

    pred_before = historical_average(train, targets)
    targets["y"] = 999.0
    pred_after = historical_average(train, targets)

    np.testing.assert_allclose(pred_before, pred_after)


def test_fold_train_excludes_eval_targets() -> None:
    split = rolling_origin_split(START, END)

    for fold in split.folds:
        assert fold.train_end == fold.eval_start
        assert fold.eval_end <= split.heldout_start
