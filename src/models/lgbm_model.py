"""LightGBM forecaster with inner_val early stopping and causal fold helpers."""

from __future__ import annotations

from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "verbosity": -1,
    "num_threads": 2,
    "seed": 42,
    "bagging_seed": 42,
    "feature_fraction_seed": 42,
}


class LGBMForecaster:
    """Train with early stopping on a held-out inner_val, never the eval fold."""

    def __init__(
        self,
        params: dict | None = None,
        num_boost_round: int = 1500,
        early_stopping_rounds: int = 100,
        categorical_feature: list[str] | str = "auto",
    ) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.categorical_feature = categorical_feature

    def fit(
        self,
        X_fit: pd.DataFrame,
        y_fit: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> LGBMForecaster:
        dtrain = lgb.Dataset(
            X_fit, label=y_fit, categorical_feature=self.categorical_feature
        )
        dval = lgb.Dataset(
            X_val,
            label=y_val,
            reference=dtrain,
            categorical_feature=self.categorical_feature,
        )
        self._booster = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        self.best_iteration_ = self._booster.best_iteration or self.num_boost_round
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = self._booster.predict(X, num_iteration=self.best_iteration_)
        return np.maximum(pred, 0.0)


def split_inner_val(
    train: pd.DataFrame, eval_start: datetime, inner_val_days: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train into fit-part and the last ``inner_val_days`` before eval."""
    cutoff = eval_start - timedelta(days=inner_val_days)
    fit_part = train[train["ts"] < cutoff]
    inner_val = train[(train["ts"] >= cutoff) & (train["ts"] < eval_start)]
    return fit_part, inner_val


def add_zone_mean(
    fit_part: pd.DataFrame, frames: list[pd.DataFrame]
) -> list[pd.DataFrame]:
    """Add a causal zone_mean fit only on fit_part to each frame."""
    means = fit_part.groupby("zone_id")["y"].mean()
    out = []
    for df in frames:
        df = df.copy()
        df["zone_mean"] = df["zone_id"].map(means).astype("float32")
        out.append(df)
    return out
