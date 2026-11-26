# NYC Taxi Demand Forecasting & Dispatch Impact

End-to-end forecasting of NYC yellow-taxi pickup demand at `zone × hour` resolution, and a test of whether better forecasts actually improve dispatch operations.

## Problem Statement

**Core question.** How much does a learned forecaster improve demand accuracy over strong time-series baselines under a leak-free rolling-origin evaluation — and does that accuracy gain translate into shorter passenger waits and higher service rates in a fleet-dispatch simulation?

**Data.** NYC TLC Yellow Taxi trip records, three consecutive months (2026-07 → 2026-09), aggregated to a complete `zone × hour` grid (263 valid taxi zones, zero-filled). Since mid-2016 TLC publishes taxi-zone IDs rather than GPS coordinates, all spatial modeling is zone-level. Timestamps are NYC local clock time (no time zone); the chosen window avoids daylight-saving transitions so every hour maps to exactly one grid bucket. The pipeline runs out-of-core in DuckDB to fit an 8 GB machine.

**Target.** Pickup count `y[z, t]` for the next hour, at every zone. Forecasts are clipped to `max(0, ŷ)` before scoring.

**Metrics.**
- **WAPE** (primary): `Σ|y − ŷ| / Σ y`. Volume-weighted, so it stays defined on zero-filled cells and reflects error relative to total traffic.
- **MAE** and **Bias** (secondary): average absolute error and mean signed error.
- RMSE is reported only as a supplement (it over-weights peak-hour outliers), never as the sole headline number.

**Evaluation protocol.** Strictly temporal — no random or K-fold split. Counting back from the end of the data (`T_end`): the last 14 days form a locked held-out test set, opened once. The preceding development window is scored with 4 expanding-window folds, each a 7-day evaluation window. The origin advances hourly with a fixed 1-hour horizon: at each origin the model sees only actuals up to that hour and predicts the next hour (walk-forward). Every transform is fit on past data only, and an automated leakage test enforces the horizon-aware lag rule.

**Dispatch impact.** Forecasts feed a lightweight fleet simulator comparing four policies (`local-only`, `nearest-greedy`, `forecast-reposition`, `oracle`) on operational KPIs:
- **Service Rate** — % of trips served.
- **Wait Time** — mean and P90, in minutes.
- **Deadhead Ratio** — % of vehicle time spent driving empty.

**Honesty about supply.** TLC records contain no real supply state (active driver counts, idle-vehicle positions). The simulator uses an assumed fleet size and reports KPIs as **relative comparisons between policies under the same assumptions** — not absolute real-world performance claims.

## Architecture

_Coming soon._

## Results

_Coming soon._

## Error Analysis

_Coming soon._

## Limitations

_Coming soon._

## Quickstart

_Coming soon._