# Case Study: JFK Airport (zone 132, Queens)

The zone contributing the largest absolute forecast error on the Development
cross-validation folds (LightGBM, held-out still locked).

## Quantitative summary

| Metric | Value |
| :--- | ---: |
| Eval hours | 672 |
| Total actual pickups | 133,543 |
| Total absolute error | 20,699 |
| Share of network absolute error | 3.7% |
| WAPE | 0.1550 |
| MAE | 30.80 |
| Bias (pred - actual) | -3.46 |
| RMSE | 41.34 |

![actual vs predicted](../reports/figures/case_study_zone_132.png)

## Largest-error hours

| Timestamp | Actual | Predicted | Abs error |
| :--- | ---: | ---: | ---: |
| 2026-08-30 17:00:00 | 479 | 325.1 | 153.9 |
| 2026-09-14 22:00:00 | 282 | 427.1 | 145.1 |
| 2026-09-07 19:00:00 | 484 | 340.4 | 143.6 |
| 2026-08-23 23:00:00 | 439 | 297.3 | 141.7 |
| 2026-08-21 01:00:00 | 280 | 139.9 | 140.1 |

## Mechanism

This is a high-volume airport zone: demand arrives in sharp, flight-driven bursts. The model's lagged and rolling features describe recent typical demand, so they smooth over sudden bursts and the model underpredicts the spikes (bias -3.46). The largest-error hours cluster around these bursts rather than steady baseline demand.

## Limitation

No external schedule or event feed is joined, so burst attribution is inferred
from the demand shape and zone identity, not verified against actual events. The
error is reported on Development CV only; the held-out window is opened once at the
model-freeze gate.
