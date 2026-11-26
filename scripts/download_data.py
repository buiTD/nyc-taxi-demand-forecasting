"""Download NYC TLC Yellow Taxi parquet + zone lookup into data/raw (idempotent)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
DEFAULT_MONTHS = ("2026-07", "2026-08", "2026-09")
LOOKUP_URL = f"{BASE_URL}/misc/taxi_zone_lookup.csv"


def remote_size(url: str) -> int | None:
    """Return Content-Length from a HEAD request, or None if unavailable."""
    proc = subprocess.run(
        ["curl", "-fsSI", "--connect-timeout", "10", "--max-time", "30", url],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    return None


def fetch(url: str, dest: Path) -> str:
    """Download url to dest unless a same-size file already exists.

    Returns 'skip' or 'download'; raises RuntimeError on a failed download.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = remote_size(url)
    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        return "skip"
    tmp = dest.with_suffix(dest.suffix + ".part")
    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "10",
            "--max-time",
            "600",
            "-o",
            str(tmp),
            url,
        ],
        check=False,
    )
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download failed (exit {proc.returncode}): {url}")
    tmp.replace(dest)
    return "download"


def main(argv: list[str] | None = None) -> int:
    """Fetch the configured months plus the zone lookup; return 1 on any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--months",
        nargs="+",
        default=list(DEFAULT_MONTHS),
        help="YYYY-MM months to fetch (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw"),
        help="output directory (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    targets = [
        (
            f"{BASE_URL}/trip-data/yellow_tripdata_{m}.parquet",
            args.out / f"yellow_tripdata_{m}.parquet",
        )
        for m in args.months
    ]
    targets.append((LOOKUP_URL, args.out / "taxi_zone_lookup.csv"))

    failures = 0
    for url, dest in targets:
        try:
            print(f"[{fetch(url, dest):8}] {dest.name}")
        except RuntimeError as exc:
            print(f"[ERROR   ] {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
