"""Select and summarize the zone contributing the most absolute forecast error."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import bias, mae, rmse, wape


def worst_zone(preds: pd.DataFrame) -> int:
    """Return the zone_id with the largest summed absolute error."""
    abs_err = (preds["y"] - preds["pred"]).abs()
    totals = abs_err.groupby(preds["zone_id"]).sum()
    return int(totals.idxmax())


def zone_error_summary(preds: pd.DataFrame, zone_id: int) -> dict:
    """Quantify one zone's error and its share of the network absolute error."""
    zone = preds[preds["zone_id"] == zone_id]
    y = zone["y"].to_numpy(dtype=np.float64)
    pred = zone["pred"].to_numpy(dtype=np.float64)
    abs_err = np.abs(y - pred)
    total_abs_all = np.abs(
        preds["y"].to_numpy(dtype=np.float64) - preds["pred"].to_numpy(dtype=np.float64)
    ).sum()
    return {
        "zone_id": zone_id,
        "n": len(zone),
        "sum_y": int(y.sum()),
        "total_abs_error": float(abs_err.sum()),
        "share_of_total_abs_error": float(abs_err.sum() / total_abs_all),
        "wape": wape(y, pred),
        "mae": mae(y, pred),
        "bias": bias(y, pred),
        "rmse": rmse(y, pred),
    }
