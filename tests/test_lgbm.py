"""Leakage and clipping tests for the LightGBM forecaster helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.lgbm_model import LGBMForecaster, add_zone_mean, split_inner_val

EVAL_START = datetime(2026, 8, 20)


def _grid() -> pd.DataFrame:
    timestamps = pd.date_range(datetime(2026, 7, 1), periods=60 * 24, freq="h")
    return pd.DataFrame(
        [
            {"zone_id": zone, "ts": ts, "y": float(zone + ts.hour)}
            for zone in [1, 2]
            for ts in timestamps
        ]
    )


def test_split_inner_val_is_last_7_days_before_eval() -> None:
    train = _grid()
    train = train[train["ts"] < EVAL_START]

    fit_part, inner_val = split_inner_val(train, EVAL_START)
    cutoff = EVAL_START - timedelta(days=7)

    assert fit_part["ts"].max() < cutoff
    assert inner_val["ts"].min() >= cutoff
    assert inner_val["ts"].max() < EVAL_START
    assert len(fit_part) + len(inner_val) == len(train)


def test_zone_mean_excludes_inner_val_and_eval() -> None:
    grid = _grid()
    train = grid[grid["ts"] < EVAL_START]
    eval_df = grid[grid["ts"] >= EVAL_START].copy()
    fit_part, inner_val = split_inner_val(train, EVAL_START)

    _, iv_before, ev_before = add_zone_mean(fit_part, [fit_part, inner_val, eval_df])

    inner_mut = inner_val.copy()
    inner_mut["y"] = 99999.0
    eval_mut = eval_df.copy()
    eval_mut["y"] = 99999.0
    _, iv_after, ev_after = add_zone_mean(fit_part, [fit_part, inner_mut, eval_mut])

    pd.testing.assert_series_equal(iv_before["zone_mean"], iv_after["zone_mean"])
    pd.testing.assert_series_equal(ev_before["zone_mean"], ev_after["zone_mean"])


def test_predict_clips_negative() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=200)

    model = LGBMForecaster(num_boost_round=30, early_stopping_rounds=5).fit(
        X.iloc[:150], y[:150], X.iloc[150:], y[150:]
    )
    pred = model.predict(X)

    assert (pred >= 0).all()
    assert 1 <= model.best_iteration_ <= 30


def test_save_model_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(150, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=150)
    model = LGBMForecaster(num_boost_round=20, early_stopping_rounds=5).fit(
        X.iloc[:100], y[:100], X.iloc[100:], y[100:]
    )

    path = tmp_path / "model.txt"
    model.save_model(path)
    loaded = lgb.Booster(model_file=str(path))

    np.testing.assert_allclose(np.maximum(loaded.predict(X), 0.0), model.predict(X))
