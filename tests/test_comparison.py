"""Tests for the multi-model comparison evaluation."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from scripts.run_training import MODELS, RIDGE_FEATURES, evaluate_folds
from src.evaluation.splitter import rolling_origin_split


def test_ridge_features_exclude_collinear_rolling_mean_3h() -> None:
    assert "rolling_mean_3h" not in RIDGE_FEATURES
    assert "lag_1" in RIDGE_FEATURES
    assert "zone_mean" in RIDGE_FEATURES


def test_evaluate_folds_covers_all_models() -> None:
    timestamps = pd.date_range(datetime(2026, 7, 1), periods=50 * 24, freq="h")
    grid = pd.DataFrame(
        {
            "zone_id": 1,
            "borough": "Manhattan",
            "ts": timestamps,
            "y": (np.arange(len(timestamps)) % 24).astype(float),
        }
    )
    split = rolling_origin_split(datetime(2026, 7, 1), datetime(2026, 8, 20), n_folds=1)

    comparison, detail = evaluate_folds(grid, split, num_boost_round=50)

    assert set(comparison["model"]) == set(MODELS)
    assert set(comparison["fold"]) == {1, "overall"}
    assert np.isfinite(comparison[["wape", "mae", "bias", "rmse"]].to_numpy()).all()
    assert detail["folds"][0]["best_iteration"] >= 1
