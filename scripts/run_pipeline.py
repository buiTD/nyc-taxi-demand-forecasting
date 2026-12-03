"""Run the demand pipeline: clean TLC months -> processed_demand.parquet + data_quality.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.pipeline import build_demand_grid


def main(argv: list[str] | None = None) -> int:
    """Build the grid, assert conservation invariants, and write parquet + JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--months", nargs="+", default=["2026-07", "2026-08", "2026-09"]
    )
    parser.add_argument("--start", default="2026-07-01 00:00:00")
    parser.add_argument("--end", default="2026-10-01 00:00:00")
    parser.add_argument(
        "--out", type=Path, default=Path("data/processed/processed_demand.parquet")
    )
    parser.add_argument(
        "--quality", type=Path, default=Path("reports/data_quality.json")
    )
    args = parser.parse_args(argv)

    months = {m: args.raw_dir / f"yellow_tripdata_{m}.parquet" for m in args.months}
    lookup = args.raw_dir / "taxi_zone_lookup.csv"

    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    quality = build_demand_grid(con, months, lookup, args.start, args.end)

    failed = [k for k, v in quality["invariants"].items() if not v]
    if failed:
        print(f"INVARIANT FAILED: {failed}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_sql = args.out.as_posix().replace("'", "''")
    con.execute(f"COPY demand TO '{out_sql}' (FORMAT PARQUET)")
    args.quality.parent.mkdir(parents=True, exist_ok=True)
    args.quality.write_text(json.dumps(quality, indent=2))

    total, grid = quality["total"], quality["grid"]
    print(
        f"n_raw={total['n_raw']:,}  n_clean={total['n_clean']:,}  "
        f"dropped={total['n_dropped_unique']:,}"
    )
    print(
        f"grid: {grid['n_zones']} zones x {grid['n_hours']} hours = {grid['rows']:,} rows"
    )
    print(f"wrote {args.out} and {args.quality}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
