"""Tests for causal baseline forecasts."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.models.baselines import historical_average, seasonal_naive

START = datetime(2026, 7, 1)


def _grid(hours: int, zones: list[int]) -> pd.DataFrame:
    timestamps = pd.date_range(START, periods=hours, freq="h")
    return pd.DataFrame(
        [
            {"zone_id": zone, "ts": ts, "y": float(i + 10 * zone)}
            for zone in zones
            for i, ts in enumerate(timestamps)
        ]
    )


def test_seasonal_naive_24h_uses_past_actual() -> None:
    grid = _grid(48, [1, 2])
    targets = grid[
        grid["ts"].isin([START + timedelta(hours=24), START + timedelta(hours=25)])
    ].copy()
    targets["y"] = 999.0

    pred = seasonal_naive(grid, targets, lag_hours=24)

    np.testing.assert_allclose(pred, [10.0, 11.0, 20.0, 21.0])


def test_seasonal_naive_168h_uses_past_actual() -> None:
    grid = _grid(200, [1, 2])
    targets = grid[
        grid["ts"].isin([START + timedelta(hours=168), START + timedelta(hours=169)])
    ].copy()
    targets["y"] = 999.0

    pred = seasonal_naive(grid, targets, lag_hours=168)

    np.testing.assert_allclose(pred, [10.0, 11.0, 20.0, 21.0])


def test_seasonal_naive_missing_history_is_nan() -> None:
    grid = _grid(24, [1])
    targets = grid.iloc[[-1]].copy()

    pred = seasonal_naive(grid, targets, lag_hours=24)

    assert math.isnan(pred[0])


def test_historical_average_uses_train_mean_only() -> None:
    timestamps = pd.date_range(START, periods=14 * 24, freq="h")
    train = pd.DataFrame(
        [
            {
                "zone_id": 1,
                "ts": ts,
                "y": float(
                    ts.hour + 100 * ts.day_of_week + 10 * ((ts - START).days // 7)
                ),
            }
            for ts in timestamps
        ]
    )
    targets = pd.DataFrame(
        [
            {"zone_id": 1, "ts": ts, "y": 999.0}
            for ts in pd.date_range(START + timedelta(days=14), periods=24, freq="h")
        ]
    )

    pred = historical_average(train, targets)

    expected = (
        targets["ts"].dt.hour.to_numpy()
        + 100 * targets["ts"].dt.day_of_week.to_numpy()
        + 5.0
    )
    np.testing.assert_allclose(pred, expected)


def test_historical_average_missing_key_is_nan() -> None:
    timestamps = pd.date_range(START, periods=24, freq="h")
    train = pd.DataFrame(
        [{"zone_id": 1, "ts": ts, "y": float(ts.hour)} for ts in timestamps]
    )
    targets = pd.DataFrame([{"zone_id": 2, "ts": ts, "y": 0.0} for ts in timestamps])

    pred = historical_average(train, targets)

    assert np.isnan(pred).all()
