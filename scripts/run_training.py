"""Rolling-origin evaluation of all models -> model_comparison.csv (+ LightGBM detail)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.metrics import bias, mae, rmse, wape
from src.evaluation.splitter import Split, rolling_origin_split
from src.features.build import build_features, drop_warmup
from src.models.baselines import historical_average, seasonal_naive
from src.models.lgbm_model import LGBMForecaster, add_zone_mean, split_inner_val
from src.models.ridge_numpy import RidgeNumPy

MODELS = (
    "seasonal_naive_24h",
    "seasonal_naive_168h",
    "historical_average",
    "ridge",
    "lightgbm",
)
# rolling_mean_3h is an exact linear combo of lag_1..3 -> dropped for Ridge only.
RIDGE_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_24",
    "lag_48",
    "lag_168",
    "rolling_std_3h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "rolling_mean_168h",
    "rolling_std_168h",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "zone_mean",
]
LGBM_CAT = ["zone_id", "borough"]


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "wape": wape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
    }


def _lgbm_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["ts", "y"])


def evaluate_folds(
    grid: pd.DataFrame, split: Split, num_boost_round: int = 1500
) -> tuple[pd.DataFrame, dict]:
    """Score every model on identical eval folds; return comparison + LightGBM detail."""
    clean = drop_warmup(build_features(grid))
    clean["borough"] = clean["borough"].astype("category")
    rows = []
    lgbm_folds = []
    all_true = []
    all_pred: dict[str, list[np.ndarray]] = {m: [] for m in MODELS}

    for i, fold in enumerate(split.folds, start=1):
        train = clean[clean["ts"] < fold.eval_start]
        eval_df = clean[
            (clean["ts"] >= fold.eval_start) & (clean["ts"] < fold.eval_end)
        ]
        y_true = eval_df["y"].to_numpy(dtype=np.float64)

        preds = {
            "seasonal_naive_24h": seasonal_naive(clean, eval_df, lag_hours=24),
            "seasonal_naive_168h": seasonal_naive(clean, eval_df, lag_hours=168),
            "historical_average": historical_average(train, eval_df),
        }

        train_r, eval_r = add_zone_mean(train, [train, eval_df])
        ridge = RidgeNumPy(alpha=1.0).fit(
            train_r[RIDGE_FEATURES].to_numpy(dtype=np.float64),
            train_r["y"].to_numpy(dtype=np.float64),
        )
        preds["ridge"] = np.maximum(
            ridge.predict(eval_r[RIDGE_FEATURES].to_numpy(dtype=np.float64)), 0.0
        )

        fit_part, inner_val = split_inner_val(train, fold.eval_start)
        fit_part, inner_val, eval_l = add_zone_mean(
            fit_part, [fit_part, inner_val, eval_df]
        )
        lgbm = LGBMForecaster(
            num_boost_round=num_boost_round, categorical_feature=LGBM_CAT
        ).fit(
            _lgbm_features(fit_part),
            fit_part["y"].to_numpy(),
            _lgbm_features(inner_val),
            inner_val["y"].to_numpy(),
        )
        preds["lightgbm"] = lgbm.predict(_lgbm_features(eval_l))

        for model in MODELS:
            pred = preds[model]
            assert pred.shape == y_true.shape
            assert np.isfinite(pred).all(), f"non-finite prediction in {model}"
            all_pred[model].append(pred)
            rows.append(
                {
                    "model": model,
                    "fold": i,
                    "n_eval": len(y_true),
                    "sum_y": int(y_true.sum()),
                    **_score(y_true, pred),
                }
            )
        all_true.append(y_true)
        lgbm_folds.append(
            {
                "fold": i,
                "eval_start": fold.eval_start.isoformat(sep=" "),
                "eval_end": fold.eval_end.isoformat(sep=" "),
                "n_fit": len(fit_part),
                "n_inner_val": len(inner_val),
                "n_eval": len(eval_df),
                "best_iteration": int(lgbm.best_iteration_),
                "metrics": _score(y_true, preds["lightgbm"]),
            }
        )
        print(
            f"fold {i}: lgbm best_iter={lgbm.best_iteration_} WAPE={rows[-1]['wape']:.4f}"
        )

    overall_true = np.concatenate(all_true)
    for model in MODELS:
        pred = np.concatenate(all_pred[model])
        rows.append(
            {
                "model": model,
                "fold": "overall",
                "n_eval": len(overall_true),
                "sum_y": int(overall_true.sum()),
                **_score(overall_true, pred),
            }
        )

    lgbm_detail = {
        "metadata": {
            "model": "lightgbm",
            "start": split.start.isoformat(sep=" "),
            "end": split.end.isoformat(sep=" "),
            "heldout_start": split.heldout_start.isoformat(sep=" "),
            "n_folds": len(split.folds),
            "num_boost_round": num_boost_round,
            "clipping": "max(0, pred)",
            "params": lgbm.params,
        },
        "folds": lgbm_folds,
    }
    return pd.DataFrame(rows), lgbm_detail


def main(argv: list[str] | None = None) -> int:
    """Evaluate all models and write the comparison CSV plus LightGBM detail JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/metrics/model_comparison.csv")
    )
    parser.add_argument(
        "--lgbm-out", type=Path, default=Path("reports/metrics/lgbm.json")
    )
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
    comparison, lgbm_detail = evaluate_folds(grid, split, args.num_boost_round)
    lgbm_detail["metadata"]["source"] = args.data.as_posix()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.out, index=False)
    args.lgbm_out.write_text(json.dumps(lgbm_detail, indent=2) + "\n", encoding="utf-8")

    overall = comparison[comparison["fold"] == "overall"].set_index("model")
    print(f"\nwrote {args.out} and {args.lgbm_out}")
    print(overall[["wape", "mae", "bias", "rmse"]].to_string())
    if overall.loc["lightgbm", "wape"] >= overall.loc["seasonal_naive_168h", "wape"]:
        print(
            "KILL-SWITCH: LightGBM does NOT beat seasonal-naive -> stop tuning, diagnose."
        )
    else:
        print("LightGBM beats seasonal-naive; kill-switch not triggered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
