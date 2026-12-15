"""Tests for error-analysis slice labels and metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.slices import (
    calendar_type,
    hour_bucket,
    slice_metrics,
    zone_density_tiers,
)


def test_hour_bucket_boundaries() -> None:
    assert hour_bucket(0) == "night_0_5"
    assert hour_bucket(5) == "night_0_5"
    assert hour_bucket(6) == "morning_peak_6_10"
    assert hour_bucket(10) == "morning_peak_6_10"
    assert hour_bucket(11) == "midday_11_15"
    assert hour_bucket(15) == "midday_11_15"
    assert hour_bucket(16) == "evening_peak_16_21"
    assert hour_bucket(21) == "evening_peak_16_21"
    assert hour_bucket(22) == "late_22_23"
    assert hour_bucket(23) == "late_22_23"


def test_calendar_type_precedence() -> None:
    assert calendar_type(1, 1) == "holiday"
    assert calendar_type(0, 1) == "holiday"
    assert calendar_type(1, 0) == "weekend"
    assert calendar_type(0, 0) == "weekday"


def test_zone_density_tiers() -> None:
    zone_mean = pd.Series({i: float(i) for i in range(1, 11)})

    tiers = zone_density_tiers(zone_mean)

    assert tiers[10] == "high"
    assert tiers[1] == "long_tail"
    assert tiers[6] == "middle"
    assert (tiers == "high").sum() == 1
    assert (tiers == "long_tail").sum() == 5


def test_slice_metrics_wape() -> None:
    df = pd.DataFrame(
        {"g": ["a", "a", "b"], "y": [2.0, 0.0, 4.0], "pred": [1.0, 0.0, 2.0]}
    )

    out = slice_metrics(df, "g").set_index("g")

    assert out.loc["a", "wape"] == pytest.approx(0.5)
    assert out.loc["b", "wape"] == pytest.approx(0.5)
    assert out.loc["a", "n"] == 2
