"""Benchmark causal baselines on rolling-origin Development folds."""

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
from src.evaluation.splitter import Split, rolling_origin_split
from src.models.baselines import historical_average, seasonal_naive

MODELS = ("seasonal_naive_24h", "seasonal_naive_168h", "historical_average")


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "wape": wape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "bias": bias(y_true, y_pred),
    }


def benchmark(grid: pd.DataFrame, split: Split) -> dict:
    """Score baselines on Development folds only; held-out remains untouched."""
    n_zones = grid["zone_id"].nunique()
    folds = []
    all_true = []
    all_pred: dict[str, list[np.ndarray]] = {name: [] for name in MODELS}

    for i, fold in enumerate(split.folds, start=1):
        train = grid[(grid["ts"] >= fold.train_start) & (grid["ts"] < fold.train_end)]
        targets = grid[(grid["ts"] >= fold.eval_start) & (grid["ts"] < fold.eval_end)]
        expected_hours = int((fold.eval_end - fold.eval_start).total_seconds() // 3600)
        assert len(targets) == expected_hours * n_zones
        assert targets["ts"].max() < split.heldout_start

        y_true = targets["y"].to_numpy(dtype=np.float64)
        preds = {
            "seasonal_naive_24h": seasonal_naive(grid, targets, lag_hours=24),
            "seasonal_naive_168h": seasonal_naive(grid, targets, lag_hours=168),
            "historical_average": historical_average(train, targets),
        }
        for name, pred in preds.items():
            assert pred.shape == y_true.shape
            assert np.isfinite(pred).all(), f"non-finite prediction in {name}"
            all_pred[name].append(pred)
        all_true.append(y_true)

        folds.append(
            {
                "fold": i,
                "train_start": fold.train_start.isoformat(sep=" "),
                "train_end": fold.train_end.isoformat(sep=" "),
                "eval_start": fold.eval_start.isoformat(sep=" "),
                "eval_end": fold.eval_end.isoformat(sep=" "),
                "n_rows": len(targets),
                "sum_y": int(y_true.sum()),
                "metrics": {name: _score(y_true, pred) for name, pred in preds.items()},
            }
        )

    overall_true = np.concatenate(all_true)
    overall = {
        "n_rows": len(overall_true),
        "sum_y": int(overall_true.sum()),
        "metrics": {
            name: _score(overall_true, np.concatenate(parts))
            for name, parts in all_pred.items()
        },
    }
    for record in [*folds, overall]:
        for scores in record["metrics"].values():
            assert np.isfinite(scores["mae"]) and np.isfinite(scores["bias"])
            assert scores["wape"] >= 0 or (
                record["sum_y"] == 0 and np.isnan(scores["wape"])
            )

    return {
        "metadata": {
            "start": split.start.isoformat(sep=" "),
            "end": split.end.isoformat(sep=" "),
            "heldout_start": split.heldout_start.isoformat(sep=" "),
            "n_folds": len(split.folds),
            "horizon_hours": 1,
            "clipping": "max(0, pred)",
            "models": list(MODELS),
        },
        "folds": folds,
        "overall": overall,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the baseline benchmark and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("reports/metrics/baselines.json")
    )
    parser.add_argument("--start", default="2026-07-01 00:00:00")
    parser.add_argument("--end", default="2026-10-01 00:00:00")
    parser.add_argument("--n-folds", type=int, default=4)
    args = parser.parse_args(argv)

    grid = (
        pd.read_parquet(args.data).sort_values(["zone_id", "ts"]).reset_index(drop=True)
    )
    split = rolling_origin_split(
        datetime.fromisoformat(args.start),
        datetime.fromisoformat(args.end),
        args.n_folds,
    )
    result = benchmark(grid, split)
    result["metadata"]["source"] = args.data.as_posix()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {args.out}")
    for name, scores in result["overall"]["metrics"].items():
        print(
            f"{name:22} WAPE={scores['wape']:.4f} MAE={scores['mae']:.4f} Bias={scores['bias']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
