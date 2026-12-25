"""LightGBM forecaster with inner_val early stopping and causal fold helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.evaluation.splitter import Split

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
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> LGBMForecaster:
        dtrain = lgb.Dataset(
            X_fit, label=y_fit, categorical_feature=self.categorical_feature
        )
        valid_sets = []
        callbacks = [lgb.log_evaluation(0)]
        if X_val is not None and self.early_stopping_rounds:
            dval = lgb.Dataset(
                X_val,
                label=y_val,
                reference=dtrain,
                categorical_feature=self.categorical_feature,
            )
            valid_sets = [dval]
            callbacks.append(
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            )
        self._booster = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        self.best_iteration_ = self._booster.best_iteration or self.num_boost_round
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = self._booster.predict(X, num_iteration=self.best_iteration_)
        return np.maximum(pred, 0.0)

    def save_model(self, path: str | Path) -> None:
        """Persist the frozen booster up to the early-stopped best iteration."""
        self._booster.save_model(str(path), num_iteration=self.best_iteration_)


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


def lightgbm_cv_predictions(
    clean: pd.DataFrame, split: Split, num_boost_round: int = 1500
) -> tuple[pd.DataFrame, list[int]]:
    """Train LightGBM per Development fold; return eval predictions + best_iters.

    ``clean`` must already carry features and a categorical ``borough`` column.
    The held-out window is never touched.
    """
    records = []
    best_iters = []
    for fold in split.folds:
        train = clean[clean["ts"] < fold.eval_start]
        eval_df = clean[
            (clean["ts"] >= fold.eval_start) & (clean["ts"] < fold.eval_end)
        ]
        fit_part, inner_val = split_inner_val(train, fold.eval_start)
        fit_part, inner_val, eval_l = add_zone_mean(
            fit_part, [fit_part, inner_val, eval_df]
        )
        model = LGBMForecaster(
            num_boost_round=num_boost_round, categorical_feature=["zone_id", "borough"]
        ).fit(
            fit_part.drop(columns=["ts", "y"]),
            fit_part["y"].to_numpy(),
            inner_val.drop(columns=["ts", "y"]),
            inner_val["y"].to_numpy(),
        )
        ctx = eval_l[
            ["zone_id", "ts", "borough", "y", "hour", "is_weekend", "is_holiday"]
        ].copy()
        ctx["pred"] = model.predict(eval_l.drop(columns=["ts", "y"]))
        records.append(ctx)
        best_iters.append(int(model.best_iteration_))
    return pd.concat(records, ignore_index=True), best_iters
