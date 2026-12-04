"""Tests for the causal feature pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features, drop_warmup

START = datetime(2026, 7, 1)


def _grid(hours: int = 200, zones: list[int] | None = None) -> pd.DataFrame:
    zones = zones or [1]
    timestamps = pd.date_range(START, periods=hours, freq="h")
    return pd.DataFrame(
        [
            {"zone_id": zone, "ts": ts, "y": float(i)}
            for zone in zones
            for i, ts in enumerate(timestamps)
        ]
    )


def test_lags_and_shifted_rolling_use_past_only() -> None:
    features = build_features(_grid())
    row = features.loc[features["ts"] == START + timedelta(hours=168)].iloc[0]

    assert row["lag_1"] == 167
    assert row["lag_2"] == 166
    assert row["lag_3"] == 165
    assert row["lag_24"] == 144
    assert row["lag_48"] == 120
    assert row["lag_168"] == 0
    assert row["rolling_mean_3h"] == pytest.approx(166.0)
    assert row["rolling_std_3h"] == pytest.approx(1.0)
    assert row["rolling_mean_24h"] == pytest.approx(155.5)
    assert row["rolling_mean_168h"] == pytest.approx(83.5)


def test_future_mutation_does_not_change_features() -> None:
    grid = _grid()
    target_ts = START + timedelta(hours=168)
    before = build_features(grid)

    mutated = grid.copy()
    mutated.loc[mutated["ts"] >= target_ts, "y"] = 999.0
    after = build_features(mutated)

    feature_cols = [c for c in before.columns if c != "y"]
    pd.testing.assert_frame_equal(
        before.loc[before["ts"] == target_ts, feature_cols],
        after.loc[after["ts"] == target_ts, feature_cols],
    )


def test_drop_warmup_removes_first_168_hours() -> None:
    features = build_features(_grid(zones=[1, 2]))

    clean = drop_warmup(features)

    assert len(clean) == (200 - 168) * 2
    assert clean.groupby("zone_id")["ts"].min().eq(START + timedelta(hours=168)).all()


def test_calendar_and_holiday_features() -> None:
    timestamps = pd.date_range(datetime(2026, 1, 1), periods=48, freq="h")
    grid = pd.DataFrame({"zone_id": 1, "ts": timestamps, "y": 0.0})

    features = build_features(grid)
    new_year = features.iloc[0]
    next_day = features.loc[features["ts"] == datetime(2026, 1, 2)].iloc[0]

    assert new_year["hour"] == 0
    assert new_year["day_of_week"] == 3
    assert new_year["is_weekend"] == 0
    assert new_year["is_holiday"] == 1
    assert new_year["hour_sin"] == pytest.approx(0.0)
    assert new_year["hour_cos"] == pytest.approx(1.0)
    assert next_day["is_holiday"] == 0


def test_feature_dtypes_are_compact() -> None:
    features = build_features(_grid())

    float_cols = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_24",
        "lag_48",
        "lag_168",
        "rolling_mean_3h",
        "rolling_std_3h",
        "rolling_mean_24h",
        "rolling_std_24h",
        "rolling_mean_168h",
        "rolling_std_168h",
        "hour_sin",
        "hour_cos",
    ]
    int_cols = ["zone_id", "y", "hour", "day_of_week", "is_weekend", "is_holiday"]

    for col in float_cols:
        assert features[col].dtype == np.dtype("float32")
    for col in int_cols:
        assert features[col].dtype in (np.dtype("int8"), np.dtype("int32"))
