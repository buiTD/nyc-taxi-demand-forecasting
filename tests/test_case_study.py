"""Tests for worst-zone selection and error summary."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.case_study import worst_zone, zone_error_summary


def test_worst_zone_picks_max_abs_error() -> None:
    df = pd.DataFrame(
        {"zone_id": [1, 1, 2, 2], "y": [10, 10, 10, 10], "pred": [9, 9, 5, 5]}
    )

    assert worst_zone(df) == 2


def test_zone_error_summary() -> None:
    df = pd.DataFrame(
        {"zone_id": [1, 1, 2], "y": [2.0, 0.0, 4.0], "pred": [1.0, 0.0, 2.0]}
    )

    summary = zone_error_summary(df, 1)

    assert summary["total_abs_error"] == 1.0
    assert summary["wape"] == pytest.approx(0.5)
    assert summary["share_of_total_abs_error"] == pytest.approx(1 / 3)
