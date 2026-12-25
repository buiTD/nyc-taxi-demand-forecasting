"""Learning curve: WAPE vs training weeks, fixed capacity, Fold 4 as validation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.learning_curve import learning_curve_weeks, train_window
from src.evaluation.metrics import wape
from src.evaluation.splitter import rolling_origin_split
from src.features.build import build_features, drop_warmup
from src.models.lgbm_model import LGBMForecaster, add_zone_mean


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["ts", "y"])


def main(argv: list[str] | None = None) -> int:
    """Train fixed-capacity LightGBM on k-week windows and plot train/val WAPE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument("--lgbm", type=Path, default=Path("reports/metrics/lgbm.json"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/metrics/learning_curve.csv")
    )
    parser.add_argument(
        "--fig", type=Path, default=Path("reports/figures/learning_curve.png")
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
    fold4 = split.folds[-1]
    clean = drop_warmup(build_features(grid))
    clean["borough"] = clean["borough"].astype("category")
    clean_start = clean["ts"].min().to_pydatetime()
    weeks = learning_curve_weeks(clean_start, fold4.eval_start)

    detail = json.loads(args.lgbm.read_text(encoding="utf-8"))
    best_iters = [f["best_iteration"] for f in detail["folds"]]
    n_estimators = int(np.median(best_iters))

    val = clean[(clean["ts"] >= fold4.eval_start) & (clean["ts"] < fold4.eval_end)]
    rows = []
    for k in weeks:
        win_start, win_end = train_window(fold4.eval_start, k)
        train = clean[(clean["ts"] >= win_start) & (clean["ts"] < win_end)]
        train_z, val_z = add_zone_mean(train, [train, val])
        model = LGBMForecaster(
            num_boost_round=n_estimators,
            early_stopping_rounds=0,
            categorical_feature=["zone_id", "borough"],
        ).fit(_features(train_z), train_z["y"].to_numpy())
        wape_train = wape(train_z["y"].to_numpy(), model.predict(_features(train_z)))
        wape_val = wape(val_z["y"].to_numpy(), model.predict(_features(val_z)))
        rows.append(
            {
                "k_weeks": k,
                "n_train": len(train),
                "wape_train": wape_train,
                "wape_val": wape_val,
            }
        )
        print(
            f"k={k} weeks: n_train={len(train)} WAPE_train={wape_train:.4f} WAPE_val={wape_val:.4f}"
        )

    curve = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(args.out, index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(curve["k_weeks"], curve["wape_train"], marker="o", label="train")
    ax.plot(
        curve["k_weeks"], curve["wape_val"], marker="o", label="validation (Fold 4)"
    )
    ax.set_xlabel("training weeks (immediately before Fold 4)")
    ax.set_ylabel("WAPE")
    ax.set_title(
        f"Learning curve (fixed n_estimators={n_estimators}, no early stopping)"
    )
    ax.legend()
    fig.tight_layout()
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=120)
    plt.close(fig)

    print(f"n_estimators={n_estimators} (median best_iter of {len(best_iters)} folds)")
    print(f"wrote {args.out} and {args.fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
