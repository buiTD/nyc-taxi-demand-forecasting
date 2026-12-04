"""Build causal zone-hour features for next-hour demand forecasting."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 24, 48, 168)
ROLLING_WINDOWS = (3, 24, 168)
WARMUP_HOURS = 168


def build_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Add lag, shifted rolling, and calendar features to a zone-hour grid.

    Every feature at target hour t uses actuals strictly before t. The first
    168 hours per zone have NaN lag_168 and can be removed with drop_warmup.
    """
    df = grid.sort_values(["zone_id", "ts"]).reset_index(drop=True).copy()
    df["zone_id"] = df["zone_id"].astype("int32")
    df["y"] = df["y"].astype("int32")

    grouped = df.groupby("zone_id", sort=False)["y"]
    for lag in LAGS:
        df[f"lag_{lag}"] = grouped.shift(lag).astype("float32")

    shifted = grouped.shift(1)
    for window in ROLLING_WINDOWS:
        rolled = shifted.groupby(df["zone_id"], sort=False).rolling(
            window, min_periods=window
        )
        df[f"rolling_mean_{window}h"] = (
            rolled.mean().reset_index(level=0, drop=True).astype("float32")
        )
        df[f"rolling_std_{window}h"] = (
            rolled.std().reset_index(level=0, drop=True).astype("float32")
        )

    ts = df["ts"]
    hour = ts.dt.hour.astype("int8")
    df["hour"] = hour
    df["day_of_week"] = ts.dt.day_of_week.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    angle = 2 * np.pi * hour.astype("float32") / 24
    df["hour_sin"] = np.sin(angle).astype("float32")
    df["hour_cos"] = np.cos(angle).astype("float32")

    years = range(int(ts.dt.year.min()), int(ts.dt.year.max()) + 1)
    holiday_dates = set(holidays.US(years=years))
    df["is_holiday"] = ts.dt.date.isin(holiday_dates).astype("int8")
    return df


def drop_warmup(features: pd.DataFrame) -> pd.DataFrame:
    """Remove rows without a full 168-hour lag history."""
    return features.loc[features["lag_168"].notna()].reset_index(drop=True)
