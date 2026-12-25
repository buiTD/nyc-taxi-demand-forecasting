"""Case study of the zone contributing the most absolute forecast error."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.case_study import worst_zone, zone_error_summary


def main(argv: list[str] | None = None) -> int:
    """Plot actual vs predicted for the worst zone and write a case-study note."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pred", type=Path, default=Path("data/processed/cv_predictions.parquet")
    )
    parser.add_argument(
        "--lookup", type=Path, default=Path("data/raw/taxi_zone_lookup.csv")
    )
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--doc-out", type=Path, default=Path("docs/case_study.md"))
    args = parser.parse_args(argv)

    preds = pd.read_parquet(args.pred)
    zone_id = worst_zone(preds)
    summary = zone_error_summary(preds, zone_id)
    lookup = pd.read_csv(args.lookup)
    meta = lookup.loc[lookup["LocationID"] == zone_id].iloc[0]
    name, borough = str(meta["Zone"]), str(meta["Borough"])

    zone = preds[preds["zone_id"] == zone_id].sort_values("ts")
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(zone["ts"], zone["y"], label="actual", linewidth=0.8)
    ax.plot(zone["ts"], zone["pred"], label="predicted", linewidth=0.8, alpha=0.8)
    ax.set_title(
        f"{name} (zone {zone_id}, {borough}): actual vs predicted, Development CV"
    )
    ax.set_ylabel("pickups per hour")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig_path = args.fig_dir / f"case_study_zone_{zone_id}.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    peak = zone.assign(abs_err=(zone["y"] - zone["pred"]).abs()).nlargest(5, "abs_err")
    peak_rows = "\n".join(
        f"| {r.ts} | {r.y:.0f} | {r.pred:.1f} | {r.abs_err:.1f} |"
        for r in peak.itertuples()
    )
    direction = "underpredicts" if summary["bias"] < 0 else "overpredicts"
    rel_fig = fig_path.as_posix()
    if "Airport" in name:
        mechanism = (
            "This is a high-volume airport zone: demand arrives in sharp, flight-driven "
            "bursts. The model's lagged and rolling features describe recent typical "
            f"demand, so they smooth over sudden bursts and the model {direction} the "
            f"spikes (bias {summary['bias']:.2f}). The largest-error hours cluster around "
            "these bursts rather than steady baseline demand."
        )
    else:
        mechanism = (
            "This is a high-volume zone, so its absolute error is the largest in the "
            "network even though its relative error is moderate. The model's lagged and "
            "rolling features smooth over sharp demand swings, so the model "
            f"{direction} the peaks (bias {summary['bias']:.2f}). The largest-error hours "
            "cluster around these swings rather than steady baseline demand."
        )

    doc = f"""# Case Study: {name} (zone {zone_id}, {borough})

The zone contributing the largest absolute forecast error on the Development
cross-validation folds (LightGBM, held-out still locked).

## Quantitative summary

| Metric | Value |
| :--- | ---: |
| Eval hours | {summary["n"]} |
| Total actual pickups | {summary["sum_y"]:,} |
| Total absolute error | {summary["total_abs_error"]:,.0f} |
| Share of network absolute error | {summary["share_of_total_abs_error"]:.1%} |
| WAPE | {summary["wape"]:.4f} |
| MAE | {summary["mae"]:.2f} |
| Bias (pred - actual) | {summary["bias"]:.2f} |
| RMSE | {summary["rmse"]:.2f} |

![actual vs predicted](../{rel_fig})

## Largest-error hours

| Timestamp | Actual | Predicted | Abs error |
| :--- | ---: | ---: | ---: |
{peak_rows}

## Mechanism

{mechanism}

## Limitation

No external schedule or event feed is joined, so burst attribution is inferred
from the demand shape and zone identity, not verified against actual events. The
error is reported on Development CV only; the held-out window is opened once at the
model-freeze gate.
"""
    args.doc_out.parent.mkdir(parents=True, exist_ok=True)
    args.doc_out.write_text(doc, encoding="utf-8")

    print(f"worst zone {zone_id} ({name}, {borough})")
    print(f"share of network abs error: {summary['share_of_total_abs_error']:.1%}")
    print(f"wrote {fig_path} and {args.doc_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
