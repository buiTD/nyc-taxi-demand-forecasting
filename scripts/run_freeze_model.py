"""Freeze the final LightGBM on Development and score the held-out window once."""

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
from src.evaluation.splitter import rolling_origin_split
from src.features.build import build_features, drop_warmup
from src.models.lgbm_model import LGBMForecaster, add_zone_mean, split_inner_val


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["ts", "y"])


def main(argv: list[str] | None = None) -> int:
    """Train the frozen model, score held-out once, and persist model + predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument(
        "--model-out", type=Path, default=Path("data/processed/model_lgbm.txt")
    )
    parser.add_argument(
        "--pred-out",
        type=Path,
        default=Path("data/processed/heldout_predictions.parquet"),
    )
    parser.add_argument(
        "--report-out", type=Path, default=Path("reports/metrics/heldout.json")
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
    clean = drop_warmup(build_features(grid))
    clean["borough"] = clean["borough"].astype("category")

    development = clean[clean["ts"] < split.heldout_start]
    heldout = clean[(clean["ts"] >= split.heldout_start) & (clean["ts"] < split.end)]
    fit_part, inner_val = split_inner_val(development, split.heldout_start)
    fit_part, inner_val, heldout_z = add_zone_mean(
        fit_part, [fit_part, inner_val, heldout]
    )

    model = LGBMForecaster(
        num_boost_round=args.num_boost_round, categorical_feature=["zone_id", "borough"]
    ).fit(
        _features(fit_part),
        fit_part["y"].to_numpy(),
        _features(inner_val),
        inner_val["y"].to_numpy(),
    )

    y_true = heldout_z["y"].to_numpy(dtype=np.float64)
    pred = model.predict(_features(heldout_z))
    assert pred.shape == y_true.shape
    assert np.isfinite(pred).all()
    metrics = {
        "wape": wape(y_true, pred),
        "mae": mae(y_true, pred),
        "bias": bias(y_true, pred),
        "rmse": rmse(y_true, pred),
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(args.model_out)
    out = heldout_z[["zone_id", "ts", "borough", "y"]].copy()
    out["pred"] = pred
    out.to_parquet(args.pred_out, index=False)

    report = {
        "metadata": {
            "model": "lightgbm",
            "frozen": True,
            "protocol": (
                "fit on Development before inner_val; inner_val = last 7 days of "
                "Development for early stopping; no refit; held-out scored once"
            ),
            "start": split.start.isoformat(sep=" "),
            "end": split.end.isoformat(sep=" "),
            "heldout_start": split.heldout_start.isoformat(sep=" "),
            "best_iteration": int(model.best_iteration_),
            "n_fit": len(fit_part),
            "n_inner_val": len(inner_val),
            "n_heldout": len(heldout),
            "num_boost_round": args.num_boost_round,
            "clipping": "max(0, pred)",
            "params": model.params,
            "source": args.data.as_posix(),
        },
        "metrics": metrics,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"FROZEN best_iteration={model.best_iteration_}")
    print(
        f"held-out (scored once): WAPE={metrics['wape']:.4f} MAE={metrics['mae']:.4f} "
        f"Bias={metrics['bias']:.4f} RMSE={metrics['rmse']:.4f}"
    )
    print(f"wrote {args.model_out}, {args.pred_out}, {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
