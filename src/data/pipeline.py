"""DuckDB pipeline: clean TLC trips into a zero-filled zone x hour demand grid."""

from __future__ import annotations

from pathlib import Path

import duckdb

ZONE_MIN = 1
ZONE_MAX = 263
MAX_DURATION_S = 21600
MAX_DISTANCE_MI = 200.0


def _sql_str(value: str) -> str:
    return value.replace("'", "''")


_RULE_EXPR = {
    "timestamp_out_of_range": (
        "pickup IS NULL OR pickup < TIMESTAMP '{start}' OR pickup >= TIMESTAMP '{end}'"
    ),
    "invalid_duration": (
        "dropoff IS NULL OR dur_s IS NULL OR dropoff < pickup "
        "OR dur_s <= 0 OR dur_s > {max_dur}"
    ),
    "invalid_distance": "distance IS NULL OR distance <= 0 OR distance > {max_dist}",
    "non_positive_fare": "fare IS NULL OR total IS NULL OR fare <= 0 OR total <= 0",
    "invalid_zone": (
        "pu IS NULL OR do_ IS NULL "
        "OR pu NOT BETWEEN {zmin} AND {zmax} OR do_ NOT BETWEEN {zmin} AND {zmax}"
    ),
}


def _flagged_union(months: dict[str, Path], start: str, end: str) -> str:
    """Build SQL that unions the monthly parquet files with per-rule boolean flags."""
    selects = [
        f"SELECT '{_sql_str(month)}' AS source_month, "
        "tpep_pickup_datetime AS pickup, tpep_dropoff_datetime AS dropoff, "
        "date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) AS dur_s, "
        "trip_distance AS distance, fare_amount AS fare, total_amount AS total, "
        f"PULocationID AS pu, DOLocationID AS do_ FROM read_parquet('{_sql_str(path.as_posix())}')"
        for month, path in months.items()
    ]
    union = " UNION ALL ".join(selects)
    fmt = {
        "start": _sql_str(start),
        "end": _sql_str(end),
        "max_dur": MAX_DURATION_S,
        "max_dist": MAX_DISTANCE_MI,
        "zmin": ZONE_MIN,
        "zmax": ZONE_MAX,
    }
    flags = ",\n  ".join(
        f"({expr.format(**fmt)}) AS f_{name}" for name, expr in _RULE_EXPR.items()
    )
    return (
        "CREATE OR REPLACE TEMP TABLE flagged AS\n"
        "SELECT source_month, pu, date_trunc('hour', pickup) AS ts,\n  "
        + flags
        + f"\nFROM ({union})"
    )


def build_demand_grid(
    con: duckdb.DuckDBPyConnection,
    months: dict[str, Path],
    lookup: Path,
    start: str,
    end: str,
) -> dict:
    """Create temp table ``demand`` (zone_id, borough, ts, y) and return quality stats.

    The grid is the Cartesian product of valid zones and every hour in [start, end),
    zero-filled where no clean trip exists. Caller exports ``demand`` and asserts the
    three conservation invariants returned in ``quality['invariants']``.

    Timestamps are NYC local clock time (naive, no time zone). [start, end) must not
    cross a daylight-saving transition, or the repeated fall-back hour collapses into
    one bucket and the hourly grid miscounts.
    """
    con.execute(_flagged_union(months, start, end))
    rule_names = list(_RULE_EXPR)
    any_flag = " OR ".join(f"f_{n}" for n in rule_names)
    rule_sums = ",\n  ".join(
        f"SUM(CASE WHEN f_{n} THEN 1 ELSE 0 END) AS {n}" for n in rule_names
    )
    rows = con.execute(
        f"SELECT source_month, COUNT(*) AS n_raw,\n  {rule_sums},\n  "
        f"SUM(CASE WHEN {any_flag} THEN 1 ELSE 0 END) AS n_dropped_unique "
        "FROM flagged GROUP BY source_month ORDER BY source_month"
    ).fetchall()
    cols = [d[0] for d in con.description]

    per_month: dict[str, dict] = {}
    tot_raw = tot_drop = 0
    for row in rows:
        rec = dict(zip(cols, row))
        n_raw, n_drop = int(rec["n_raw"]), int(rec["n_dropped_unique"])
        per_month[rec["source_month"]] = {
            "n_raw": n_raw,
            "rules": {n: int(rec[n]) for n in rule_names},
            "n_dropped_unique": n_drop,
            "n_clean": n_raw - n_drop,
        }
        tot_raw += n_raw
        tot_drop += n_drop
    tot_clean = tot_raw - tot_drop

    con.execute(
        f"CREATE OR REPLACE TEMP TABLE clean_hourly AS SELECT pu AS zone_id, ts, COUNT(*) AS y "
        f"FROM flagged WHERE NOT ({any_flag}) GROUP BY pu, ts"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE zones AS SELECT CAST(LocationID AS INTEGER) AS zone_id, "
        f"Borough AS borough FROM read_csv('{_sql_str(lookup.as_posix())}', header=true) "
        f"WHERE LocationID BETWEEN {ZONE_MIN} AND {ZONE_MAX}"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE hours AS SELECT unnest(generate_series("
        f"TIMESTAMP '{start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) AS ts"
    )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE demand AS SELECT z.zone_id, z.borough, h.ts, "
        "CAST(COALESCE(c.y, 0) AS INTEGER) AS y FROM zones z CROSS JOIN hours h "
        "LEFT JOIN clean_hourly c ON c.zone_id = z.zone_id AND c.ts = h.ts"
    )

    n_zones = con.execute("SELECT COUNT(*) FROM zones").fetchone()[0]
    n_hours = con.execute("SELECT COUNT(*) FROM hours").fetchone()[0]
    grid_rows = con.execute("SELECT COUNT(*) FROM demand").fetchone()[0]
    sum_y = int(con.execute("SELECT COALESCE(SUM(y), 0) FROM demand").fetchone()[0])

    return {
        "source_months": list(months),
        "window": {"start": start, "end": end},
        "per_month": per_month,
        "total": {
            "n_raw": tot_raw,
            "n_dropped_unique": tot_drop,
            "n_clean": tot_clean,
        },
        "grid": {"n_zones": n_zones, "n_hours": n_hours, "rows": grid_rows},
        "invariants": {
            "rows_eq_zones_x_hours": grid_rows == n_zones * n_hours,
            "sum_y_eq_n_clean": sum_y == tot_clean,
            "n_raw_eq_clean_plus_dropped": tot_raw == tot_clean + tot_drop,
        },
    }
