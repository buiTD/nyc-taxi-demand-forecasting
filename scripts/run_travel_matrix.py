"""Build Development-only travel-time matrix and destination distribution."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.pipeline import _sql_str
from src.evaluation.splitter import rolling_origin_split
from src.simulator.travel_matrix import (
    MIN_BUCKET_TRIPS,
    MIN_PAIR_TRIPS,
    build_travel_artifacts,
)


def main(argv: list[str] | None = None) -> int:
    """Compute, verify, and export W5.1 travel artifacts from raw TLC parquet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--months", nargs="+", default=["2026-07", "2026-08", "2026-09"]
    )
    parser.add_argument("--start", default="2026-07-01 00:00:00")
    parser.add_argument("--end", default="2026-10-01 00:00:00")
    parser.add_argument("--min-pair-trips", type=int, default=MIN_PAIR_TRIPS)
    parser.add_argument("--min-bucket-trips", type=int, default=MIN_BUCKET_TRIPS)
    parser.add_argument(
        "--travel-out",
        type=Path,
        default=Path("data/processed/travel_time_matrix.parquet"),
    )
    parser.add_argument(
        "--dest-out",
        type=Path,
        default=Path("data/processed/dest_distribution.parquet"),
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("reports/metrics/travel_matrix_summary.json"),
    )
    args = parser.parse_args(argv)

    split = rolling_origin_split(
        datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    )
    heldout_start = split.heldout_start.strftime("%Y-%m-%d %H:%M:%S")
    months = {m: args.raw_dir / f"yellow_tripdata_{m}.parquet" for m in args.months}
    lookup = args.raw_dir / "taxi_zone_lookup.csv"

    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    summary = build_travel_artifacts(
        con,
        months,
        lookup,
        args.start,
        heldout_start,
        min_pair_trips=args.min_pair_trips,
        min_bucket_trips=args.min_bucket_trips,
    )

    failed = [k for k, v in summary["invariants"].items() if not v]
    if failed:
        print(f"INVARIANT FAILED: {failed}", file=sys.stderr)
        return 1

    for path, table in (
        (args.travel_out, "travel_time_matrix"),
        (args.dest_out, "dest_distribution"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        out_sql = _sql_str(path.as_posix())
        con.execute(f"COPY {table} TO '{out_sql}' (FORMAT PARQUET)")

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")

    ds = summary["dev_stats"]
    tm = summary["travel_matrix"]
    dd = summary["dest_distribution"]
    print(
        f"dev_trips={ds['n_dev_trips']:,}  median_trip_min={ds['median_trip_min']:.2f}  "
        f"f_guess={ds['f_guess']:.1f}"
    )
    print(f"travel_matrix: {tm['rows']:,} rows  sources={tm['sources']}")
    print(
        f"dest_distribution: {dd['rows']:,} rows  {dd['n_cells']:,} cells  "
        f"sources={dd['sources']}"
    )
    print(f"wrote {args.travel_out}, {args.dest_out}, and {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
