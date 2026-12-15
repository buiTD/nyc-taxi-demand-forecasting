"""Error-analysis slice labels and per-slice metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import bias, mae, rmse, wape


def hour_bucket(hour: int) -> str:
    """Map an hour (0-23) to one of five demand day-parts."""
    if hour <= 5:
        return "night_0_5"
    if hour <= 10:
        return "morning_peak_6_10"
    if hour <= 15:
        return "midday_11_15"
    if hour <= 21:
        return "evening_peak_16_21"
    return "late_22_23"


def calendar_type(is_weekend: int, is_holiday: int) -> str:
    """Holiday takes precedence over weekend, then weekday."""
    if is_holiday:
        return "holiday"
    if is_weekend:
        return "weekend"
    return "weekday"


def zone_density_tiers(zone_mean: pd.Series) -> pd.Series:
    """Split zones into high (top 10%), middle, and long_tail (bottom 50%)."""
    q90 = zone_mean.quantile(0.90)
    q50 = zone_mean.quantile(0.50)
    tiers = pd.Series("middle", index=zone_mean.index, dtype=object)
    tiers[zone_mean >= q90] = "high"
    tiers[zone_mean < q50] = "long_tail"
    return tiers


def slice_metrics(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Compute WAPE/MAE/Bias/RMSE within each value of column ``by``."""
    rows = []
    for key, group in df.groupby(by, observed=True):
        y = group["y"].to_numpy(dtype=np.float64)
        pred = group["pred"].to_numpy(dtype=np.float64)
        rows.append(
            {
                by: key,
                "n": len(group),
                "sum_y": int(y.sum()),
                "wape": wape(y, pred),
                "mae": mae(y, pred),
                "bias": bias(y, pred),
                "rmse": rmse(y, pred),
            }
        )
    return pd.DataFrame(rows)
