"""Conservation tests for the demand pipeline on synthetic, self-contained data."""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.data.pipeline import build_demand_grid

START = "2026-07-01 00:00:00"
END = "2026-07-02 00:00:00"

# (pickup, dropoff, distance, fare, total, pu, do)
ROWS = [
    ("2026-07-01 00:10", "2026-07-01 00:30", 2.0, 10.0, 12.0, 1, 2),  # clean
    ("2026-07-01 01:15", "2026-07-01 01:45", 3.0, 15.0, 18.0, 2, 3),  # clean
    ("2026-07-01 23:30", "2026-07-01 23:50", 1.0, 5.0, 6.0, 3, 1),  # clean
    ("2026-06-30 23:00", "2026-06-30 23:20", 2.0, 10.0, 12.0, 1, 2),  # timestamp
    ("2026-07-01 02:00", "2026-07-01 01:00", 2.0, 10.0, 12.0, 1, 2),  # duration
    ("2026-07-01 03:00", "2026-07-01 03:20", 0.0, 10.0, 12.0, 1, 2),  # distance
    ("2026-07-01 04:00", "2026-07-01 04:20", 2.0, -5.0, 12.0, 1, 2),  # fare
    ("2026-07-01 05:00", "2026-07-01 05:20", 2.0, 10.0, 12.0, 264, 2),  # zone
    ("2026-06-30 22:00", "2026-06-30 21:00", -1.0, -5.0, -6.0, 265, 264),  # all five
]


def _make_inputs(tmp_path: Path) -> tuple[dict[str, Path], Path]:
    """Write a 3-zone lookup and a 9-row parquet with planted rule violations."""
    lookup = tmp_path / "taxi_zone_lookup.csv"
    lookup.write_text(
        "LocationID,Borough,Zone,service_zone\n"
        "1,Manhattan,Zone A,Yellow Zone\n"
        "2,Queens,Zone B,Yellow Zone\n"
        "3,Brooklyn,Zone C,Yellow Zone\n"
        "264,Unknown,N/A,N/A\n"
        "265,N/A,Outside of NYC,N/A\n"
    )
    parquet = tmp_path / "yellow_tripdata_2026-07.parquet"
    values = ",\n".join(
        f"('{p}', '{d}', {dist}, {fare}, {total}, {pu}, {do})"
        for p, d, dist, fare, total, pu, do in ROWS
    )
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
          SELECT CAST(pickup AS TIMESTAMP) AS tpep_pickup_datetime,
                 CAST(dropoff AS TIMESTAMP) AS tpep_dropoff_datetime,
                 distance AS trip_distance, fare AS fare_amount, total AS total_amount,
                 pu AS PULocationID, do_ AS DOLocationID
          FROM (VALUES {values}) AS t(pickup, dropoff, distance, fare, total, pu, do_)
        ) TO '{parquet.as_posix().replace("'", "''")}' (FORMAT PARQUET)
        """
    )
    con.close()
    return {"2026-07": parquet}, lookup


def test_conservation_invariants(tmp_path: Path) -> None:
    months, lookup = _make_inputs(tmp_path)
    con = duckdb.connect()
    quality = build_demand_grid(con, months, lookup, START, END)

    assert all(quality["invariants"].values())
    total = quality["total"]
    assert total["n_raw"] == 9
    assert total["n_dropped_unique"] == 6
    assert total["n_clean"] == 3
    assert total["n_raw"] == total["n_clean"] + total["n_dropped_unique"]

    grid = quality["grid"]
    assert grid["n_zones"] == 3
    assert grid["n_hours"] == 24
    assert grid["rows"] == 3 * 24
    assert con.execute("SELECT SUM(y) FROM demand").fetchone()[0] == 3
    con.close()


def test_per_rule_counts_and_unique(tmp_path: Path) -> None:
    months, lookup = _make_inputs(tmp_path)
    con = duckdb.connect()
    quality = build_demand_grid(con, months, lookup, START, END)

    rules = quality["per_month"]["2026-07"]["rules"]
    assert rules == {
        "timestamp_out_of_range": 2,
        "invalid_duration": 2,
        "invalid_distance": 2,
        "non_positive_fare": 2,
        "invalid_zone": 2,
    }
    # Per-rule sum (10) exceeds unique dropped (6): the all-five row overlaps.
    assert sum(rules.values()) == 10
    assert quality["per_month"]["2026-07"]["n_dropped_unique"] == 6
    con.close()


def test_clean_rows_land_in_correct_cell(tmp_path: Path) -> None:
    months, lookup = _make_inputs(tmp_path)
    con = duckdb.connect()
    build_demand_grid(con, months, lookup, START, END)

    rows = con.execute(
        "SELECT zone_id, ts, y FROM demand WHERE y > 0 ORDER BY zone_id, ts"
    ).fetchall()
    assert len(rows) == 3
    assert {(z, y) for z, _, y in rows} == {(1, 1), (2, 1), (3, 1)}
    con.close()


def test_null_fields_are_dropped(tmp_path: Path) -> None:
    lookup = tmp_path / "taxi_zone_lookup.csv"
    lookup.write_text(
        "LocationID,Borough,Zone,service_zone\n1,Manhattan,Zone A,Yellow Zone\n"
    )
    parquet = tmp_path / "yellow_tripdata_2026-07.parquet"
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
          SELECT CAST(pickup AS TIMESTAMP) AS tpep_pickup_datetime,
                 CAST(dropoff AS TIMESTAMP) AS tpep_dropoff_datetime,
                 distance AS trip_distance, fare AS fare_amount, total AS total_amount,
                 pu AS PULocationID, do_ AS DOLocationID
          FROM (VALUES
            ('2026-07-01 00:10', NULL, 2.0, 10.0, 12.0, 1, 1),
            ('2026-07-01 01:10', '2026-07-01 01:30', NULL, 10.0, 12.0, 1, 1),
            ('2026-07-01 02:10', '2026-07-01 02:30', 2.0, NULL, 12.0, 1, 1),
            (NULL, '2026-07-01 03:30', 2.0, 10.0, 12.0, 1, 1)
          ) AS t(pickup, dropoff, distance, fare, total, pu, do_)
        ) TO '{parquet.as_posix().replace("'", "''")}' (FORMAT PARQUET)
        """
    )
    con.close()

    con = duckdb.connect()
    quality = build_demand_grid(con, {"2026-07": parquet}, lookup, START, END)

    assert all(quality["invariants"].values())
    assert quality["total"] == {"n_raw": 4, "n_dropped_unique": 4, "n_clean": 0}
    con.close()


def test_path_with_apostrophe(tmp_path: Path) -> None:
    folder = tmp_path / "it's"
    folder.mkdir()
    months, lookup = _make_inputs(folder)
    con = duckdb.connect()

    quality = build_demand_grid(con, months, lookup, START, END)

    assert all(quality["invariants"].values())
    con.close()
