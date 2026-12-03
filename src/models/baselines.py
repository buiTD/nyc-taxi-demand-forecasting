"""Causal baseline forecasts for zone-hour demand."""

from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_naive(
    grid: pd.DataFrame, targets: pd.DataFrame, lag_hours: int
) -> np.ndarray:
    """Forecast each target from the same zone ``lag_hours`` earlier.

    Missing history yields NaN rather than a fabricated zero.
    """
    if lag_hours < 1:
        raise ValueError("lag_hours must be positive")
    lookup = targets[["zone_id", "ts"]].copy()
    lookup["ts"] = lookup["ts"] - pd.Timedelta(hours=lag_hours)
    merged = lookup.merge(
        grid[["zone_id", "ts", "y"]],
        on=["zone_id", "ts"],
        how="left",
        validate="many_to_one",
    )
    return merged["y"].to_numpy(dtype=np.float64)


def historical_average(train: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Forecast from train-only means keyed by zone, weekday, and hour.

    Weekday uses pandas convention Monday=0. The means are fixed by ``train``;
    target actuals are never read.
    """
    keys = ["zone_id", "day_of_week", "hour"]
    train_keys = train[["zone_id", "ts", "y"]].assign(
        day_of_week=train["ts"].dt.day_of_week, hour=train["ts"].dt.hour
    )
    means = (
        train_keys.groupby(keys, sort=False)["y"].mean().rename("pred").reset_index()
    )
    target_keys = targets[["zone_id", "ts"]].assign(
        day_of_week=targets["ts"].dt.day_of_week, hour=targets["ts"].dt.hour
    )
    merged = target_keys.merge(means, on=keys, how="left", validate="many_to_one")
    return merged["pred"].to_numpy(dtype=np.float64)
