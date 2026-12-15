"""Error analysis of LightGBM on Development CV folds; held-out stays locked."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.slices import (
    calendar_type,
    hour_bucket,
    slice_metrics,
    zone_density_tiers,
)
from src.evaluation.splitter import rolling_origin_split
from src.features.build import build_features, drop_warmup
from src.models.lgbm_model import lightgbm_cv_predictions

SLICES = [
    ("zone_tier", "zone_density"),
    ("hour_bucket", "hour_bucket"),
    ("calendar", "calendar"),
]


def main(argv: list[str] | None = None) -> int:
    """Slice LightGBM CV errors three ways and write tables + figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument(
        "--pred-out", type=Path, default=Path("data/processed/cv_predictions.parquet")
    )
    parser.add_argument(
        "--table-out", type=Path, default=Path("reports/metrics/error_slices.csv")
    )
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--start", default="2026-07-01 00:00:00")
    parser.add_argument("--end", default="2026-10-01 00:00:00")
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--num-boost-round", type=int, default=1500)
    args = parser.parse_args(argv)

    grid = (
        pd.read_parquet(args.data).sort_values(["zone_id", "ts"]).reset_index(drop=True)
    )
    split = rolling_origin_split(
        datetime.fromisoformat(args.start),
        datetime.fromisoformat(args.end),
        args.n_folds,
    )
    clean = drop_warmup(build_features(grid))
    clean["borough"] = clean["borough"].astype("category")
    preds, best_iters = lightgbm_cv_predictions(clean, split, args.num_boost_round)

    zone_mean_dev = (
        grid[grid["ts"] < split.heldout_start].groupby("zone_id")["y"].mean()
    )
    tiers = zone_density_tiers(zone_mean_dev)
    preds["zone_tier"] = preds["zone_id"].map(tiers)
    preds["hour_bucket"] = preds["hour"].map(hour_bucket)
    preds["calendar"] = [
        calendar_type(int(w), int(h))
        for w, h in zip(preds["is_weekend"], preds["is_holiday"])
    ]

    args.pred_out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(args.pred_out, index=False)

    tables = []
    for col, name in SLICES:
        table = slice_metrics(preds, col).rename(columns={col: "slice_value"})
        table.insert(0, "slice_type", name)
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.table_out, index=False)

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    for _, name in SLICES:
        table = combined[combined["slice_type"] == name]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(table["slice_value"], table["wape"], color="#4C72B0")
        ax.set_ylabel("WAPE")
        ax.set_title(f"LightGBM WAPE by {name} (Development CV)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(args.fig_dir / f"error_wape_by_{name}.png", dpi=120)
        plt.close(fig)

    print(f"median best_iter={int(np.median(best_iters))} over {len(best_iters)} folds")
    print(f"wrote {args.pred_out}, {args.table_out}, figures in {args.fig_dir}")
    print(combined.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
