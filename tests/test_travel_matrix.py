"""Tests for Development-only travel-time matrix and destination distribution."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from src.evaluation.slices import hour_bucket
from src.simulator.travel_matrix import (
    HOUR_BUCKETS,
    TAU_INTRA_MIN,
    build_travel_artifacts,
)

START = "2026-07-01 00:00:00"
HELDOUT_START = "2026-07-02 00:00:00"

LOOKUP_CSV = (
    "LocationID,Borough,Zone,service_zone\n"
    "1,Manhattan,Zone A,Yellow Zone\n"
    "2,Manhattan,Zone B,Yellow Zone\n"
    "3,Queens,Zone C,Boro Zone\n"
    "4,Staten Island,Zone D,Boro Zone\n"
    "264,Unknown,N/A,N/A\n"
    "265,N/A,Outside of NYC,N/A\n"
)


def _write_fixture(
    base: Path,
    trips: list[
        tuple[
            str | None,
            str | None,
            float | None,
            float | None,
            float | None,
            int | None,
            int | None,
        ]
    ],
) -> tuple[dict[str, Path], Path]:
    lookup = base / "taxi_zone_lookup.csv"
    lookup.write_text(LOOKUP_CSV)
    parquet = base / "yellow_tripdata_2026-07.parquet"
    vals = []
    for p, d, dist, fare, total, pu, do_ in trips:
        p_sql = "NULL" if p is None else f"CAST('{p}' AS TIMESTAMP)"
        d_sql = "NULL" if d is None else f"CAST('{d}' AS TIMESTAMP)"
        dist_sql = "NULL" if dist is None else str(dist)
        fare_sql = "NULL" if fare is None else str(fare)
        total_sql = "NULL" if total is None else str(total)
        pu_sql = "NULL" if pu is None else str(pu)
        do_sql = "NULL" if do_ is None else str(do_)
        vals.append(
            f"({p_sql}, {d_sql}, {dist_sql}, {fare_sql}, {total_sql}, {pu_sql}, {do_sql})"
        )
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
          SELECT pickup AS tpep_pickup_datetime,
                 dropoff AS tpep_dropoff_datetime,
                 distance AS trip_distance,
                 fare AS fare_amount,
                 total AS total_amount,
                 pu AS PULocationID,
                 do_ AS DOLocationID
          FROM (VALUES {", ".join(vals)}) AS t(pickup, dropoff, distance, fare, total, pu, do_)
        ) TO '{parquet.as_posix().replace("'", "''")}' (FORMAT PARQUET)
        """
    )
    con.close()
    return {"2026-07": parquet}, lookup


def _trip(
    pickup: str, duration_min: float, pu: int, do_: int
) -> tuple[str, str, float, float, float, int, int]:
    t0 = datetime.fromisoformat(pickup)
    t1 = t0 + timedelta(minutes=duration_min)
    return (
        t0.strftime("%Y-%m-%d %H:%M:%S"),
        t1.strftime("%Y-%m-%d %H:%M:%S"),
        2.0,
        10.0,
        12.0,
        pu,
        do_,
    )


def _base_trips() -> list[
    tuple[
        str | None,
        str | None,
        float | None,
        float | None,
        float | None,
        int | None,
        int | None,
    ]
]:
    """Construct 30 clean Development trips exercising all 3 fallback tiers.

    - (1, 2): 15 trips at 10 min (night_0_5) -> direct
    - (1, 1): 5 trips at 8 min (night_0_5) -> direct (keeps 8 min, not TAU_INTRA_MIN=2.0)
    - (1, 3): 3 trips at 24 min (midday_11_15) -> borough_pair (Manhattan->Queens = 30.0)
    - (2, 1): 2 trips at 20 min (morning_peak_6_10) -> borough_pair (Manhattan->Manhattan = 10.0)
    - (2, 3): 5 trips at 30 min (evening_peak_16_21) -> direct
    - (4, 3): 0 trips and no Staten Island->Queens trips -> global (10.0)
    - Zone 1 night_0_5 = 20 trips (zone_bucket); midday_11_15 = 3 (zone); zone 4 = 0 (global).
    """
    trips: list[
        tuple[
            str | None,
            str | None,
            float | None,
            float | None,
            float | None,
            int | None,
            int | None,
        ]
    ] = []
    # 15 trips (1 -> 2) at 10 min in night_0_5
    for i in range(15):
        trips.append(_trip(f"2026-07-01 01:{i:02d}:00", 10.0, 1, 2))
    # 5 trips (1 -> 1) at 8 min in night_0_5
    for i in range(5):
        trips.append(_trip(f"2026-07-01 02:{i:02d}:00", 8.0, 1, 1))
    # 3 trips (1 -> 3) at 24 min in midday_11_15 (<5 for travel matrix, <20 for dest bucket)
    for i in range(3):
        trips.append(_trip(f"2026-07-01 12:{i:02d}:00", 24.0, 1, 3))
    # 2 trips (2 -> 1) at 20 min in morning_peak_6_10 (<5 for travel matrix)
    for i in range(2):
        trips.append(_trip(f"2026-07-01 08:{i:02d}:00", 20.0, 2, 1))
    # 5 trips (2 -> 3) at 30 min in evening_peak_16_21 (direct, sets Manhattan->Queens median = 30.0)
    for i in range(5):
        trips.append(_trip(f"2026-07-01 18:{i:02d}:00", 30.0, 2, 3))
    return trips


def test_no_heldout_leakage(tmp_path: Path) -> None:
    base = _base_trips()
    with_heldout = base + [
        _trip("2026-07-02 00:00:00", 200.0, 4, 3),
        _trip("2026-07-02 00:05:00", 200.0, 4, 3),
        _trip("2026-07-02 00:10:00", 200.0, 1, 4),
    ]

    d1, d2 = tmp_path / "clean", tmp_path / "heldout"
    d1.mkdir()
    d2.mkdir()
    m1, l1 = _write_fixture(d1, base)
    m2, l2 = _write_fixture(d2, with_heldout)

    c1, c2 = duckdb.connect(), duckdb.connect()
    s1 = build_travel_artifacts(c1, m1, l1, START, HELDOUT_START)
    s2 = build_travel_artifacts(c2, m2, l2, START, HELDOUT_START)

    assert s1["dev_stats"] == s2["dev_stats"]
    t1 = c1.execute(
        "SELECT * FROM travel_time_matrix ORDER BY pu_zone_id, do_zone_id"
    ).fetchall()
    t2 = c2.execute(
        "SELECT * FROM travel_time_matrix ORDER BY pu_zone_id, do_zone_id"
    ).fetchall()
    assert t1 == t2

    p1 = c1.execute(
        "SELECT * FROM dest_distribution ORDER BY pu_zone_id, hour_bucket, do_zone_id"
    ).fetchall()
    p2 = c2.execute(
        "SELECT * FROM dest_distribution ORDER BY pu_zone_id, hour_bucket, do_zone_id"
    ).fetchall()
    assert p1 == p2
    c1.close()
    c2.close()


def test_cleaning_rules_match_w1(tmp_path: Path) -> None:
    bad = [
        (
            "2026-06-30 23:59:59",
            "2026-07-01 00:10:00",
            2.0,
            10.0,
            12.0,
            1,
            2,
        ),  # out of range
        (
            "2026-07-01 02:00:00",
            "2026-07-01 02:00:00",
            2.0,
            10.0,
            12.0,
            1,
            2,
        ),  # dur == 0
        (
            "2026-07-01 02:00:00",
            "2026-07-01 09:00:00",
            2.0,
            10.0,
            12.0,
            1,
            2,
        ),  # dur > 21600
        (
            "2026-07-01 03:00:00",
            "2026-07-01 03:10:00",
            0.0,
            10.0,
            12.0,
            1,
            2,
        ),  # dist == 0
        (
            "2026-07-01 04:00:00",
            "2026-07-01 04:10:00",
            2.0,
            0.0,
            12.0,
            1,
            2,
        ),  # fare == 0
        (
            "2026-07-01 04:00:00",
            "2026-07-01 04:10:00",
            2.0,
            10.0,
            -1.0,
            1,
            2,
        ),  # total < 0
        (
            "2026-07-01 05:00:00",
            "2026-07-01 05:10:00",
            2.0,
            10.0,
            12.0,
            264,
            2,
        ),  # invalid PU
        (
            "2026-07-01 05:00:00",
            "2026-07-01 05:10:00",
            2.0,
            10.0,
            12.0,
            1,
            265,
        ),  # invalid DO
        ("2026-07-01 06:00:00", None, 2.0, 10.0, 12.0, 1, 2),  # NULL dropoff
        (
            "2026-07-01 06:00:00",
            "2026-07-01 06:10:00",
            None,
            10.0,
            12.0,
            1,
            2,
        ),  # NULL dist
        (
            "2026-07-01 06:00:00",
            "2026-07-01 06:10:00",
            2.0,
            None,
            12.0,
            1,
            2,
        ),  # NULL fare
    ]
    months, lookup = _write_fixture(tmp_path, _base_trips() + bad)
    con = duckdb.connect()
    summary = build_travel_artifacts(con, months, lookup, START, HELDOUT_START)

    assert summary["dev_stats"]["n_dev_trips"] == len(_base_trips())
    assert all(summary["invariants"].values())
    con.close()


def test_travel_matrix_three_tier_fallback_and_intra_separation(tmp_path: Path) -> None:
    months, lookup = _write_fixture(tmp_path, _base_trips())
    con = duckdb.connect()
    summary = build_travel_artifacts(con, months, lookup, START, HELDOUT_START)

    assert all(summary["invariants"].values())
    assert summary["travel_matrix"]["rows"] == 4 * 4
    assert TAU_INTRA_MIN == 2.0
    assert summary["tau_intra_min"] == 2.0

    rows = {
        (pu, do_): (med, n, src)
        for pu, do_, med, n, src in con.execute(
            "SELECT pu_zone_id, do_zone_id, median_min, n_trips, source FROM travel_time_matrix"
        ).fetchall()
    }

    # Direct pair (>= 5 trips)
    assert rows[(1, 2)][2] == "direct"
    assert rows[(1, 2)][0] == pytest.approx(10.0)
    assert rows[(1, 2)][1] == 15

    # Intra-zone PU == DO keeps actual trip median (8.0), NOT TAU_INTRA_MIN (2.0)
    assert rows[(1, 1)][2] == "direct"
    assert rows[(1, 1)][0] == pytest.approx(8.0)

    # Same-borough fallback: (2, 1) has 2 trips (< 5) -> Manhattan->Manhattan median (10.0)
    assert rows[(2, 1)][2] == "borough_pair"
    assert rows[(2, 1)][0] == pytest.approx(10.0)
    assert rows[(2, 1)][1] == 2

    # Directed cross-borough fallback: (1, 3) has 3 trips (< 5) -> Manhattan->Queens median (30.0)
    assert rows[(1, 3)][2] == "borough_pair"
    assert rows[(1, 3)][0] == pytest.approx(30.0)
    assert rows[(1, 3)][1] == 3

    # Global fallback: cross-borough unobserved (4, 3) uses cross-borough median (30.0);
    # same-borough unobserved (4, 4) uses overall global median (10.0).
    assert rows[(4, 3)][2] == "global"
    assert rows[(4, 3)][0] == pytest.approx(30.0)
    assert rows[(4, 3)][1] == 0
    assert rows[(4, 4)][2] == "global"
    assert rows[(4, 4)][0] == pytest.approx(10.0)
    assert rows[(4, 4)][1] == 0

    con.close()


def test_dest_distribution_fallback_and_conservation(tmp_path: Path) -> None:
    months, lookup = _write_fixture(tmp_path, _base_trips())
    con = duckdb.connect()
    summary = build_travel_artifacts(con, months, lookup, START, HELDOUT_START)

    assert all(summary["invariants"].values())
    assert summary["dest_distribution"]["n_cells"] == 4 * 5

    # Every (pu_zone_id, hour_bucket) sums to 1.0 with strictly positive probabilities.
    cell_sums = con.execute(
        "SELECT pu_zone_id, hour_bucket, SUM(prob), MIN(prob), MIN(source), MAX(source) "
        "FROM dest_distribution GROUP BY 1, 2"
    ).fetchall()
    assert len(cell_sums) == 4 * 5
    for _, _, s_prob, min_prob, s_min, s_max in cell_sums:
        assert s_prob == pytest.approx(1.0, abs=1e-6)
        assert min_prob > 0.0
        assert s_min == s_max

    def _cell(pu: int, bucket: str) -> tuple[str, dict[int, float]]:
        data = con.execute(
            "SELECT do_zone_id, prob, source FROM dest_distribution "
            "WHERE pu_zone_id = ? AND hour_bucket = ?",
            [pu, bucket],
        ).fetchall()
        return data[0][2], {d: p for d, p, _ in data}

    # Zone 1, night_0_5: 20 trips (15 -> 2, 5 -> 1) -> zone_bucket
    src, dist = _cell(1, "night_0_5")
    assert src == "zone_bucket"
    assert dist[2] == pytest.approx(0.75)
    assert dist[1] == pytest.approx(0.25)

    # Zone 1, midday_11_15: 3 trips (< 20) -> falls back to zone 1 overall (23 trips: 15->2, 5->1, 3->3)
    src, dist = _cell(1, "midday_11_15")
    assert src == "zone"
    assert dist[2] == pytest.approx(15 / 23)
    assert dist[1] == pytest.approx(5 / 23)
    assert dist[3] == pytest.approx(3 / 23)

    # Zone 4: 0 pickups anywhere -> falls back to global across all 30 trips (15->2, 5->1, 2->1, 3->3, 5->3)
    for bucket in HOUR_BUCKETS:
        src, dist = _cell(4, bucket)
        assert src == "global"
        assert dist[2] == pytest.approx(15 / 30)
        assert dist[1] == pytest.approx(7 / 30)
        assert dist[3] == pytest.approx(8 / 30)

    con.close()


def test_hour_bucket_boundaries_match_slices(tmp_path: Path) -> None:
    boundary_hours = [0, 5, 6, 10, 11, 15, 16, 21, 22, 23]
    trips = [_trip(f"2026-07-01 {h:02d}:15:00", 10.0, 1, 2) for h in boundary_hours]
    months, lookup = _write_fixture(tmp_path, trips)
    con = duckdb.connect()
    build_travel_artifacts(
        con, months, lookup, START, HELDOUT_START, min_bucket_trips=1
    )

    expected = {hour_bucket(h) for h in boundary_hours}
    assert set(HOUR_BUCKETS) == expected

    actual_bucket_counts = dict(
        con.execute(
            "SELECT hour_bucket, COUNT(*) FROM sim_dev_trips GROUP BY 1"
        ).fetchall()
    )
    assert actual_bucket_counts == {
        "night_0_5": 2,
        "morning_peak_6_10": 2,
        "midday_11_15": 2,
        "evening_peak_16_21": 2,
        "late_22_23": 2,
    }
    con.close()


def test_path_with_apostrophe(tmp_path: Path) -> None:
    folder = tmp_path / "it's"
    folder.mkdir()
    months, lookup = _write_fixture(folder, _base_trips())
    con = duckdb.connect()
    summary = build_travel_artifacts(con, months, lookup, START, HELDOUT_START)
    assert all(summary["invariants"].values())
    con.close()


def test_empty_development_window_raises(tmp_path: Path) -> None:
    months, lookup = _write_fixture(
        tmp_path, [_trip("2026-07-02 01:00:00", 10.0, 1, 2)]
    )
    con = duckdb.connect()
    with pytest.raises(ValueError, match="no clean trips"):
        build_travel_artifacts(con, months, lookup, START, HELDOUT_START)
    con.close()


def test_cli_main_smoke(tmp_path: Path) -> None:
    import json

    from scripts.run_travel_matrix import main

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _write_fixture(raw_dir, _base_trips())

    travel_out = tmp_path / "out" / "travel.parquet"
    dest_out = tmp_path / "out" / "dest.parquet"
    summary_out = tmp_path / "out" / "summary.json"

    rc = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--months",
            "2026-07",
            "--start",
            "2026-07-01 00:00:00",
            "--end",
            "2026-08-20 00:00:00",
            "--travel-out",
            str(travel_out),
            "--dest-out",
            str(dest_out),
            "--summary-out",
            str(summary_out),
        ]
    )
    assert rc == 0
    assert travel_out.exists()
    assert dest_out.exists()
    assert summary_out.exists()
    summary = json.loads(summary_out.read_text())
    assert summary["window"]["heldout_start"] == "2026-08-06 00:00:00"
    assert all(summary["invariants"].values())
