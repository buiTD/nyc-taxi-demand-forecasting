"""Tests for baseline benchmark aggregation."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime

import pandas as pd
import pytest

from scripts.run_baselines import benchmark
from src.evaluation.splitter import rolling_origin_split

START = datetime(2026, 7, 1)
END = datetime(2026, 7, 31)


def _grid(y_func: Callable[[pd.Timestamp], float]) -> pd.DataFrame:
    timestamps = pd.date_range(START, periods=30 * 24, freq="h")
    return pd.DataFrame(
        {"zone_id": 1, "ts": timestamps, "y": [y_func(ts) for ts in timestamps]}
    )


def test_benchmark_overall_metrics() -> None:
    grid = _grid(lambda ts: float((ts - START).days))
    split = rolling_origin_split(START, END, n_folds=1)

    result = benchmark(grid, split)
    overall = result["overall"]
    metrics = overall["metrics"]

    assert overall["n_rows"] == 168
    assert overall["sum_y"] == 2016
    assert metrics["seasonal_naive_24h"]["wape"] == pytest.approx(1 / 12)
    assert metrics["seasonal_naive_24h"]["mae"] == pytest.approx(1.0)
    assert metrics["seasonal_naive_24h"]["bias"] == pytest.approx(-1.0)
    assert metrics["seasonal_naive_168h"]["wape"] == pytest.approx(7 / 12)
    assert metrics["seasonal_naive_168h"]["mae"] == pytest.approx(7.0)
    assert metrics["seasonal_naive_168h"]["bias"] == pytest.approx(-7.0)
    assert metrics["historical_average"]["wape"] == pytest.approx(2 / 3)
    assert metrics["historical_average"]["mae"] == pytest.approx(8.0)
    assert metrics["historical_average"]["bias"] == pytest.approx(-8.0)


def test_zero_demand_reports_nan_wape() -> None:
    grid = _grid(lambda ts: 0.0)
    split = rolling_origin_split(START, END, n_folds=1)

    result = benchmark(grid, split)

    for scores in result["overall"]["metrics"].values():
        assert math.isnan(scores["wape"])
        assert scores["mae"] == 0.0
        assert scores["bias"] == 0.0
