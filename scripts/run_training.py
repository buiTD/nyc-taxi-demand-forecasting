"""Train LightGBM on rolling-origin Development folds with inner_val early stopping."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.metrics import bias, mae, wape
from src.evaluation.splitter import rolling_origin_split
from src.features.build import build_features, drop_warmup
from src.models.lgbm_model import LGBMForecaster, add_zone_mean, split_inner_val

CAT_COLS = ["zone_id", "borough"]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["ts", "y"])


def train_folds(grid: pd.DataFrame, split, num_boost_round: int) -> dict:
    """Train LightGBM per fold; inner_val drives early stopping, eval is scored once."""
    clean = drop_warmup(build_features(grid))
    clean["borough"] = clean["borough"].astype("category")
    folds = []

    for i, fold in enumerate(split.folds, start=1):
        train = clean[clean["ts"] < fold.eval_start]
        eval_df = clean[
            (clean["ts"] >= fold.eval_start) & (clean["ts"] < fold.eval_end)
        ]
        fit_part, inner_val = split_inner_val(train, fold.eval_start)
        fit_part, inner_val, eval_df = add_zone_mean(
            fit_part, [fit_part, inner_val, eval_df]
        )

        model = LGBMForecaster(
            num_boost_round=num_boost_round, categorical_feature=CAT_COLS
        ).fit(
            _features(fit_part),
            fit_part["y"].to_numpy(),
            _features(inner_val),
            inner_val["y"].to_numpy(),
        )
        y_true = eval_df["y"].to_numpy(dtype=np.float64)
        pred = model.predict(_features(eval_df))
        assert pred.shape == y_true.shape
        assert np.isfinite(pred).all()

        folds.append(
            {
                "fold": i,
                "eval_start": fold.eval_start.isoformat(sep=" "),
                "eval_end": fold.eval_end.isoformat(sep=" "),
                "n_fit": len(fit_part),
                "n_inner_val": len(inner_val),
                "n_eval": len(eval_df),
                "best_iteration": int(model.best_iteration_),
                "metrics": {
                    "wape": wape(y_true, pred),
                    "mae": mae(y_true, pred),
                    "bias": bias(y_true, pred),
                },
            }
        )
        print(
            f"fold {i}: best_iter={model.best_iteration_} "
            f"WAPE={folds[-1]['metrics']['wape']:.4f}"
        )

    return {
        "metadata": {
            "model": "lightgbm",
            "start": split.start.isoformat(sep=" "),
            "end": split.end.isoformat(sep=" "),
            "heldout_start": split.heldout_start.isoformat(sep=" "),
            "n_folds": len(split.folds),
            "num_boost_round": num_boost_round,
            "clipping": "max(0, pred)",
            "params": model.params,
        },
        "folds": folds,
    }


def main(argv: list[str] | None = None) -> int:
    """Run LightGBM training and write a per-fold JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument("--out", type=Path, default=Path("reports/metrics/lgbm.json"))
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
    result = train_folds(grid, split, args.num_boost_round)
    result["metadata"]["source"] = args.data.as_posix()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
