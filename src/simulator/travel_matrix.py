"""Development-only travel-time matrix and conditional destination distributions.

Both artifacts are computed strictly from clean TLC trips with pickup timestamp
in ``[start, heldout_start)``, reusing the cleaning rules in ``src.data.pipeline``.
Diagonal entries ``pu == do`` retain the median in-zone *trip* duration; same-zone
pickup approach time is exposed separately as ``TAU_INTRA_MIN = 2.0`` minutes.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb

from src.data.pipeline import (
    _RULE_EXPR,
    MAX_DISTANCE_MI,
    MAX_DURATION_S,
    ZONE_MAX,
    ZONE_MIN,
    _sql_str,
)

TAU_INTRA_MIN: float = 2.0
MIN_PAIR_TRIPS: int = 5
MIN_BUCKET_TRIPS: int = 20
HOUR_BUCKETS: tuple[str, ...] = (
    "night_0_5",
    "morning_peak_6_10",
    "midday_11_15",
    "evening_peak_16_21",
    "late_22_23",
)


def _clean_dev_sql(months: dict[str, Path], start: str, heldout_start: str) -> str:
    """Build SQL materializing clean Development trips into ``sim_dev_trips``."""
    selects = [
        "SELECT tpep_pickup_datetime AS pickup, tpep_dropoff_datetime AS dropoff, "
        "date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) AS dur_s, "
        "trip_distance AS distance, fare_amount AS fare, total_amount AS total, "
        f"PULocationID AS pu, DOLocationID AS do_ FROM read_parquet('{_sql_str(p.as_posix())}')"
        for p in months.values()
    ]
    fmt = {
        "start": _sql_str(start),
        "end": _sql_str(heldout_start),
        "max_dur": MAX_DURATION_S,
        "max_dist": MAX_DISTANCE_MI,
        "zmin": ZONE_MIN,
        "zmax": ZONE_MAX,
    }
    any_bad = " OR ".join(f"({expr.format(**fmt)})" for expr in _RULE_EXPR.values())
    return (
        "CREATE OR REPLACE TEMP TABLE sim_dev_trips AS\n"
        "SELECT CAST(pu AS INTEGER) AS pu, CAST(do_ AS INTEGER) AS do_,\n"
        "  dur_s / 60.0 AS dur_min,\n"
        "  CASE\n"
        "    WHEN EXTRACT('hour' FROM pickup) <= 5 THEN 'night_0_5'\n"
        "    WHEN EXTRACT('hour' FROM pickup) <= 10 THEN 'morning_peak_6_10'\n"
        "    WHEN EXTRACT('hour' FROM pickup) <= 15 THEN 'midday_11_15'\n"
        "    WHEN EXTRACT('hour' FROM pickup) <= 21 THEN 'evening_peak_16_21'\n"
        "    ELSE 'late_22_23'\n"
        "  END AS hour_bucket\n"
        f"FROM ({' UNION ALL '.join(selects)})\n"
        f"WHERE NOT ({any_bad})"
    )


def build_travel_artifacts(
    con: duckdb.DuckDBPyConnection,
    months: dict[str, Path],
    lookup: Path,
    start: str,
    heldout_start: str,
    min_pair_trips: int = MIN_PAIR_TRIPS,
    min_bucket_trips: int = MIN_BUCKET_TRIPS,
) -> dict:
    """Create ``travel_time_matrix`` and ``dest_distribution`` temp tables and summarize.

    Args:
        con: Open DuckDB connection (caller sets ``memory_limit``).
        months: Mapping of month label to raw TLC parquet path.
        lookup: Path to ``taxi_zone_lookup.csv``.
        start: Inclusive Development start timestamp (ISO format).
        heldout_start: Exclusive Development end / held-out start timestamp.
        min_pair_trips: Minimum trip count for a direct ``(PU, DO)`` median.
        min_bucket_trips: Minimum trip count for ``P(d | z, hour_bucket)``.

    Returns:
        Summary dictionary with Development stats, fallback counts, and invariants.
    """
    t0 = datetime.fromisoformat(start)
    t1 = datetime.fromisoformat(heldout_start)
    delta_s = (t1 - t0).total_seconds()
    if delta_s <= 0 or delta_s % 3600 != 0:
        raise ValueError(
            "heldout_start must be a positive whole number of hours after start"
        )
    if min_pair_trips < 1 or min_bucket_trips < 1:
        raise ValueError("minimum trip thresholds must be positive")
    dev_hours = int(delta_s // 3600)

    con.execute(_clean_dev_sql(months, start, heldout_start))
    n_dev_trips, median_trip_min = con.execute(
        "SELECT COUNT(*), MEDIAN(dur_min) FROM sim_dev_trips"
    ).fetchone()
    n_dev_trips = int(n_dev_trips)
    if n_dev_trips == 0:
        raise ValueError("no clean trips found in Development window")
    median_trip_min = float(median_trip_min)

    con.execute(
        "CREATE OR REPLACE TEMP TABLE sim_zones AS "
        "SELECT CAST(LocationID AS INTEGER) AS zone_id, Borough AS borough "
        f"FROM read_csv('{_sql_str(lookup.as_posix())}', header=true) "
        f"WHERE LocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}"
    )
    bucket_values = ", ".join(f"('{b}')" for b in HOUR_BUCKETS)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE sim_buckets AS SELECT b AS hour_bucket "
        f"FROM (VALUES {bucket_values}) AS t(b)"
    )

    # Travel-time matrix: direct -> directed (pu_borough, do_borough) -> global.
    # Unobserved cross-borough pairs fall back to cross-borough median so they do
    # not slip under the 15-min pickup cap via the Manhattan-heavy global median.
    cross_boro_median_min = con.execute(
        "SELECT MEDIAN(t.dur_min) FROM sim_dev_trips t "
        "JOIN sim_zones zp ON t.pu = zp.zone_id "
        "JOIN sim_zones zd ON t.do_ = zd.zone_id "
        "WHERE zp.borough != zd.borough"
    ).fetchone()[0]
    cross_fallback = (
        float(cross_boro_median_min)
        if cross_boro_median_min is not None
        else median_trip_min
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE travel_time_matrix AS
        WITH pair_stats AS (
          SELECT pu, do_, COUNT(*) AS n_trips, MEDIAN(dur_min) AS pair_med
          FROM sim_dev_trips
          GROUP BY pu, do_
        ),
        boro_stats AS (
          SELECT zp.borough AS pu_b, zd.borough AS do_b, MEDIAN(t.dur_min) AS boro_med
          FROM sim_dev_trips t
          JOIN sim_zones zp ON t.pu = zp.zone_id
          JOIN sim_zones zd ON t.do_ = zd.zone_id
          GROUP BY zp.borough, zd.borough
        )
        SELECT
          zpu.zone_id AS pu_zone_id,
          zdo.zone_id AS do_zone_id,
          CAST(
            CASE
              WHEN COALESCE(p.n_trips, 0) >= {int(min_pair_trips)} THEN p.pair_med
              WHEN b.boro_med IS NOT NULL THEN b.boro_med
              WHEN zpu.borough != zdo.borough THEN {cross_fallback!r}
              ELSE {median_trip_min!r}
            END AS FLOAT
          ) AS median_min,
          CAST(COALESCE(p.n_trips, 0) AS INTEGER) AS n_trips,
          CASE
            WHEN COALESCE(p.n_trips, 0) >= {int(min_pair_trips)} THEN 'direct'
            WHEN b.boro_med IS NOT NULL THEN 'borough_pair'
            ELSE 'global'
          END AS source
        FROM sim_zones zpu
        CROSS JOIN sim_zones zdo
        LEFT JOIN pair_stats p ON p.pu = zpu.zone_id AND p.do_ = zdo.zone_id
        LEFT JOIN boro_stats b ON b.pu_b = zpu.borough AND b.do_b = zdo.borough
        """
    )

    # Destination distribution P(d | z, hour_bucket): zone_bucket -> zone -> global.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE dest_distribution AS
        WITH bucket_counts AS (
          SELECT pu, hour_bucket, do_, COUNT(*) AS cnt
          FROM sim_dev_trips
          GROUP BY pu, hour_bucket, do_
        ),
        bucket_totals AS (
          SELECT pu, hour_bucket, SUM(cnt) AS total_cnt
          FROM bucket_counts
          GROUP BY pu, hour_bucket
        ),
        zone_counts AS (
          SELECT pu, do_, COUNT(*) AS cnt
          FROM sim_dev_trips
          GROUP BY pu, do_
        ),
        zone_totals AS (
          SELECT pu, SUM(cnt) AS total_cnt
          FROM zone_counts
          GROUP BY pu
        ),
        global_counts AS (
          SELECT do_, COUNT(*) AS cnt
          FROM sim_dev_trips
          GROUP BY do_
        ),
        cell_tier AS (
          SELECT
            z.zone_id AS pu_zone_id,
            hb.hour_bucket,
            CAST(COALESCE(bt.total_cnt, 0) AS INTEGER) AS n_cell_trips,
            CASE
              WHEN COALESCE(bt.total_cnt, 0) >= {int(min_bucket_trips)} THEN 'zone_bucket'
              WHEN COALESCE(zt.total_cnt, 0) > 0 THEN 'zone'
              ELSE 'global'
            END AS source
          FROM sim_zones z
          CROSS JOIN sim_buckets hb
          LEFT JOIN bucket_totals bt ON bt.pu = z.zone_id AND bt.hour_bucket = hb.hour_bucket
          LEFT JOIN zone_totals zt ON zt.pu = z.zone_id
        )
        SELECT
          ct.pu_zone_id,
          ct.hour_bucket,
          bc.do_ AS do_zone_id,
          CAST(bc.cnt AS DOUBLE) / bt.total_cnt AS prob,
          ct.n_cell_trips,
          ct.source
        FROM cell_tier ct
        JOIN bucket_counts bc ON bc.pu = ct.pu_zone_id AND bc.hour_bucket = ct.hour_bucket
        JOIN bucket_totals bt ON bt.pu = ct.pu_zone_id AND bt.hour_bucket = ct.hour_bucket
        WHERE ct.source = 'zone_bucket'
        UNION ALL
        SELECT
          ct.pu_zone_id,
          ct.hour_bucket,
          zc.do_ AS do_zone_id,
          CAST(zc.cnt AS DOUBLE) / zt.total_cnt AS prob,
          ct.n_cell_trips,
          ct.source
        FROM cell_tier ct
        JOIN zone_counts zc ON zc.pu = ct.pu_zone_id
        JOIN zone_totals zt ON zt.pu = ct.pu_zone_id
        WHERE ct.source = 'zone'
        UNION ALL
        SELECT
          ct.pu_zone_id,
          ct.hour_bucket,
          gc.do_ AS do_zone_id,
          CAST(gc.cnt AS DOUBLE) / {n_dev_trips} AS prob,
          ct.n_cell_trips,
          ct.source
        FROM cell_tier ct
        CROSS JOIN global_counts gc
        WHERE ct.source = 'global'
        """
    )

    n_zones = int(con.execute("SELECT COUNT(*) FROM sim_zones").fetchone()[0])
    tm_rows, tm_bad = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN median_min IS NULL OR isnan(median_min) "
        "OR isinf(median_min) OR median_min <= 0 THEN 1 ELSE 0 END) "
        "FROM travel_time_matrix"
    ).fetchone()
    tm_sources = {
        "direct": 0,
        "borough_pair": 0,
        "global": 0,
        **dict(
            con.execute(
                "SELECT source, COUNT(*) FROM travel_time_matrix GROUP BY source"
            ).fetchall()
        ),
    }

    dd_rows = int(con.execute("SELECT COUNT(*) FROM dest_distribution").fetchone()[0])
    dd_cell_stats = con.execute(
        "SELECT pu_zone_id, hour_bucket, SUM(prob) AS s, MIN(prob) AS m, MIN(source) AS src "
        "FROM dest_distribution GROUP BY 1, 2"
    ).fetchall()
    dd_cells = len(dd_cell_stats)
    dd_probs_ok = dd_cells > 0 and all(
        abs(float(s) - 1.0) < 1e-6 and float(m) > 0.0 for _, _, s, m, _ in dd_cell_stats
    )
    dd_sources = {"zone_bucket": 0, "zone": 0, "global": 0}
    for _, _, _, _, src in dd_cell_stats:
        dd_sources[src] += 1

    mean_trips_per_hour = n_dev_trips / dev_hours
    f_guess = mean_trips_per_hour * (median_trip_min + TAU_INTRA_MIN) / 60.0

    return {
        "source_months": list(months),
        "window": {
            "start": start,
            "heldout_start": heldout_start,
            "dev_hours": dev_hours,
        },
        "tau_intra_min": TAU_INTRA_MIN,
        "min_pair_trips": min_pair_trips,
        "min_bucket_trips": min_bucket_trips,
        "dev_stats": {
            "n_dev_trips": n_dev_trips,
            "n_zones": n_zones,
            "mean_trips_per_hour": mean_trips_per_hour,
            "median_trip_min": median_trip_min,
            "cross_borough_median_min": (
                float(cross_boro_median_min)
                if cross_boro_median_min is not None
                else None
            ),
            "f_guess": f_guess,
        },
        "travel_matrix": {
            "rows": int(tm_rows),
            "sources": tm_sources,
        },
        "dest_distribution": {
            "rows": dd_rows,
            "n_cells": dd_cells,
            "sources": dd_sources,
        },
        "invariants": {
            "travel_rows_eq_zones_sq": int(tm_rows) == n_zones * n_zones,
            "travel_all_positive_finite": int(tm_bad or 0) == 0,
            "dest_covers_all_zone_buckets": dd_cells == n_zones * len(HOUR_BUCKETS),
            "dest_probs_sum_to_one": dd_probs_ok,
        },
    }
