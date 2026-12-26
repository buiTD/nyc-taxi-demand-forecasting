"""High-performance fleet-dispatch simulator engine using idle_count + heapq.

Uses dense zone indices (``0..N-1``), Python lists for the hot loop, pre-sampled
per-seed trip traces shared across policies/fleet sizes, and a priority queue of
``(free_time, dest_idx, is_reposition)`` completion events.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.data.pipeline import _sql_str
from src.evaluation.slices import hour_bucket
from src.simulator.travel_matrix import HOUR_BUCKETS, TAU_INTRA_MIN

W_MAX_MIN: float = 15.0
_BUCKET_TO_IDX: dict[str, int] = {b: i for i, b in enumerate(HOUR_BUCKETS)}


@dataclass(frozen=True)
class SimEnvironment:
    """Static simulation arrays indexed by dense zone position ``0..N-1``."""

    zone_ids: list[int]
    zone_to_idx: dict[int, int]
    travel_time: list[list[float]]
    inbound_pickup: list[list[tuple[int, float]]]
    inbound_reposition: list[list[tuple[int, float]]]
    dest_cdf: np.ndarray
    init_zone_probs: np.ndarray
    w_max_min: float = W_MAX_MIN


@dataclass(frozen=True)
class TripTrace:
    """Pre-sampled trip request stream for one seed across a contiguous horizon."""

    seed: int
    n_hours: int
    day_labels: list[str]
    hour_day_idx: list[int]
    hour_offsets: list[int]
    req_times: list[float]
    req_origins: list[int]
    req_dests: list[int]


@dataclass(frozen=True)
class SimResult:
    """Aggregate and per-calendar-day KPIs for one simulation run."""

    fleet_size: int
    total_requests: int
    served: int
    unserved: int
    service_rate: float
    wait_mean_min: float
    wait_p90_min: float
    deadhead_ratio: float
    deadhead_min: float
    active_min: float
    reposition_count: int
    reposition_min: float
    daily_metrics: list[dict[str, float | int | str]]


DispatchFn = Callable[[int, list[int], SimEnvironment], tuple[int, float] | None]
RepositionFn = Callable[
    [int, float, list[int], SimEnvironment], list[tuple[int, int, float]]
]


def build_environment(
    travel_df: pd.DataFrame,
    dest_df: pd.DataFrame,
    dev_demand_df: pd.DataFrame,
    w_max_min: float = W_MAX_MIN,
) -> SimEnvironment:
    """Build a dense-indexed ``SimEnvironment`` from tabular artifacts."""
    zone_ids = sorted(int(z) for z in travel_df["pu_zone_id"].unique())
    n_zones = len(zone_ids)
    if n_zones == 0:
        raise ValueError("travel_df must contain at least one zone")
    zone_to_idx = {z: i for i, z in enumerate(zone_ids)}

    tt = np.full((n_zones, n_zones), np.inf, dtype=np.float64)
    pu_idx = travel_df["pu_zone_id"].map(zone_to_idx).to_numpy(dtype=np.intp)
    do_idx = travel_df["do_zone_id"].map(zone_to_idx).to_numpy(dtype=np.intp)
    tt[pu_idx, do_idx] = travel_df["median_min"].to_numpy(dtype=np.float64)
    if not np.isfinite(tt).all():
        raise ValueError("travel_df must cover every (pu_zone_id, do_zone_id) pair")
    travel_time: list[list[float]] = tt.tolist()

    inbound_pickup: list[list[tuple[int, float]]] = []
    inbound_reposition: list[list[tuple[int, float]]] = []
    for z in range(n_zones):
        # Option A: always inspect same-zone idle cars at TAU_INTRA_MIN before neighbors.
        neighbors = [
            (c, travel_time[c][z])
            for c in range(n_zones)
            if c != z and travel_time[c][z] <= w_max_min
        ]
        neighbors.sort(key=lambda item: (item[1], item[0]))
        pickup_list = [(z, TAU_INTRA_MIN)] if TAU_INTRA_MIN <= w_max_min else []
        pickup_list.extend(neighbors)
        inbound_pickup.append(pickup_list)
        inbound_reposition.append(neighbors)

    dest_probs = np.zeros((n_zones, len(HOUR_BUCKETS), n_zones), dtype=np.float64)
    d_pu = dest_df["pu_zone_id"].map(zone_to_idx).to_numpy(dtype=np.intp)
    d_b = dest_df["hour_bucket"].map(_BUCKET_TO_IDX).to_numpy(dtype=np.intp)
    d_do = dest_df["do_zone_id"].map(zone_to_idx).to_numpy(dtype=np.intp)
    dest_probs[d_pu, d_b, d_do] = dest_df["prob"].to_numpy(dtype=np.float64)

    dest_cdf = np.empty_like(dest_probs)
    for z in range(n_zones):
        for b in range(len(HOUR_BUCKETS)):
            row = dest_probs[z, b]
            row_sum = float(row.sum())
            if row_sum <= 0.0:
                raise ValueError(
                    f"missing destination distribution for zone={zone_ids[z]}, "
                    f"hour_bucket={HOUR_BUCKETS[b]}"
                )
            norm = row / row_sum
            cdf = np.cumsum(norm)
            last_pos = int(np.flatnonzero(norm > 0.0)[-1])
            # Force trailing entries to 1.0 so searchsorted(..., side="right")
            # cannot land on a zero-probability destination.
            cdf[last_pos:] = 1.0
            dest_cdf[z, b] = cdf

    zone_totals = dev_demand_df.groupby("zone_id")["y"].sum()
    init_weights = np.array(
        [float(zone_totals.get(z, 0.0)) for z in zone_ids], dtype=np.float64
    )
    total_w = float(init_weights.sum())
    init_zone_probs = (
        init_weights / total_w
        if total_w > 0.0
        else np.full(n_zones, 1.0 / n_zones, dtype=np.float64)
    )

    return SimEnvironment(
        zone_ids=zone_ids,
        zone_to_idx=zone_to_idx,
        travel_time=travel_time,
        inbound_pickup=inbound_pickup,
        inbound_reposition=inbound_reposition,
        dest_cdf=dest_cdf,
        init_zone_probs=init_zone_probs,
        w_max_min=w_max_min,
    )


def load_environment(
    travel_path: Path,
    dest_path: Path,
    demand_path: Path,
    heldout_start: str,
    w_max_min: float = W_MAX_MIN,
) -> SimEnvironment:
    """Load parquet artifacts via DuckDB (out-of-core limit) into ``SimEnvironment``."""
    con = duckdb.connect()
    try:
        con.execute("SET memory_limit='3GB'")
        travel_df = con.execute(
            "SELECT pu_zone_id, do_zone_id, median_min "
            f"FROM read_parquet('{_sql_str(travel_path.as_posix())}')"
        ).df()
        dest_df = con.execute(
            "SELECT pu_zone_id, hour_bucket, do_zone_id, prob "
            f"FROM read_parquet('{_sql_str(dest_path.as_posix())}')"
        ).df()
        dev_demand_df = con.execute(
            "SELECT zone_id, SUM(y) AS y "
            f"FROM read_parquet('{_sql_str(demand_path.as_posix())}') "
            f"WHERE ts < TIMESTAMP '{_sql_str(heldout_start)}' GROUP BY zone_id"
        ).df()
    finally:
        con.close()
    return build_environment(travel_df, dest_df, dev_demand_df, w_max_min=w_max_min)


def init_fleet(fleet_size: int, init_zone_probs: np.ndarray) -> list[int]:
    """Allocate ``fleet_size`` vehicles deterministically via largest remainder."""
    if fleet_size < 0:
        raise ValueError("fleet_size must be non-negative")
    n_zones = len(init_zone_probs)
    if fleet_size == 0:
        return [0] * n_zones
    probs = np.asarray(init_zone_probs, dtype=np.float64)
    total = float(probs.sum())
    if total <= 0.0:
        raise ValueError("init_zone_probs must sum to a positive value")
    quotas = (probs / total) * fleet_size
    counts = np.floor(quotas).astype(np.int64)
    remainder = fleet_size - int(counts.sum())
    if remainder > 0:
        frac = quotas - counts
        order = np.argsort(-frac, kind="mergesort")
        counts[order[:remainder]] += 1
    return [int(c) for c in counts]


def sample_trace(demand_df: pd.DataFrame, env: SimEnvironment, seed: int) -> TripTrace:
    """Pre-sample one reproducible trip trace across contiguous hourly buckets."""
    if demand_df.empty:
        raise ValueError("demand_df must not be empty")
    timestamps = pd.DatetimeIndex(sorted(pd.to_datetime(demand_df["ts"]).unique()))
    n_hours = len(timestamps)
    if (
        n_hours > 1
        and not ((timestamps[1:] - timestamps[:-1]) == pd.Timedelta(hours=1)).all()
    ):
        raise ValueError("demand_df timestamps must be contiguous 1-hour buckets")

    day_labels: list[str] = []
    day_to_idx: dict[str, int] = {}
    hour_day_idx: list[int] = []
    hour_bucket_idx: list[int] = []
    for ts in timestamps:
        day = ts.strftime("%Y-%m-%d")
        if day not in day_to_idx:
            day_to_idx[day] = len(day_labels)
            day_labels.append(day)
        hour_day_idx.append(day_to_idx[day])
        hour_bucket_idx.append(_BUCKET_TO_IDX[hour_bucket(int(ts.hour))])

    grouped = {
        ts: grp
        for ts, grp in demand_df.assign(ts=pd.to_datetime(demand_df["ts"])).groupby(
            "ts", sort=True
        )
    }

    rng = np.random.default_rng(seed)
    hour_offsets: list[int] = [0]
    req_times: list[float] = []
    req_origins: list[int] = []
    req_dests: list[int] = []
    dest_cdf = env.dest_cdf
    zone_to_idx = env.zone_to_idx

    for h, ts in enumerate(timestamps):
        grp = grouped[ts]
        pos = grp[grp["y"] > 0]
        if pos.empty:
            hour_offsets.append(len(req_times))
            continue

        b_idx = hour_bucket_idx[h]
        orig_parts: list[np.ndarray] = []
        dest_parts: list[np.ndarray] = []
        for z_raw, y_raw in zip(
            pos["zone_id"].to_numpy(dtype=np.int64),
            pos["y"].to_numpy(dtype=np.int64),
            strict=True,
        ):
            y_i = int(y_raw)
            z_idx = zone_to_idx[int(z_raw)]
            orig_parts.append(np.full(y_i, z_idx, dtype=np.int32))
            u = rng.random(y_i)
            dests = np.searchsorted(dest_cdf[z_idx, b_idx], u, side="right")
            dest_parts.append(dests.astype(np.int32, copy=False))

        orig_arr = np.concatenate(orig_parts)
        dest_arr = np.concatenate(dest_parts)
        times_arr = h * 60.0 + rng.uniform(0.0, 60.0, size=len(orig_arr))
        order = np.argsort(times_arr, kind="mergesort")

        req_times.extend(times_arr[order].tolist())
        req_origins.extend(orig_arr[order].tolist())
        req_dests.extend(dest_arr[order].tolist())
        hour_offsets.append(len(req_times))

    return TripTrace(
        seed=seed,
        n_hours=n_hours,
        day_labels=day_labels,
        hour_day_idx=hour_day_idx,
        hour_offsets=hour_offsets,
        req_times=req_times,
        req_origins=req_origins,
        req_dests=req_dests,
    )


def nearest_greedy_dispatch(
    orig_idx: int, idle_count: list[int], env: SimEnvironment
) -> tuple[int, float] | None:
    """Return the first idle vehicle in Option-A pickup order within ``w_max_min``."""
    for car_idx, t_pickup in env.inbound_pickup[orig_idx]:
        if idle_count[car_idx] > 0:
            return car_idx, t_pickup
    return None


def _kpi_ratio(num: float, den: float) -> float:
    return num / den if den > 0.0 else float("nan")


def run_simulation(
    env: SimEnvironment,
    trace: TripTrace,
    fleet_size: int,
    dispatch_fn: DispatchFn,
    reposition_fn: RepositionFn | None = None,
) -> SimResult:
    """Simulate a pre-sampled trace with ``idle_count + heapq`` event accounting."""
    idle = init_fleet(fleet_size, env.init_zone_probs)
    heap: list[tuple[float, int, bool]] = []
    busy_trip = 0
    busy_reposition = 0

    heappush = heapq.heappush
    heappop = heapq.heappop
    travel_time = env.travel_time
    req_times = trace.req_times
    req_origins = trace.req_origins
    req_dests = trace.req_dests
    hour_offsets = trace.hour_offsets
    hour_day_idx = trace.hour_day_idx

    n_days = len(trace.day_labels)
    day_served = [0] * n_days
    day_unserved = [0] * n_days
    day_deadhead = [0.0] * n_days
    day_active = [0.0] * n_days
    day_waits: list[list[float]] = [[] for _ in range(n_days)]

    served = 0
    unserved = 0
    deadhead_min = 0.0
    active_min = 0.0
    reposition_count = 0
    reposition_min = 0.0
    waits: list[float] = []
    waits_append = waits.append

    for h in range(trace.n_hours):
        d_idx = hour_day_idx[h]
        d_waits_append = day_waits[d_idx].append
        start_i = hour_offsets[h]
        end_i = hour_offsets[h + 1]

        for i in range(start_i, end_i):
            t_req = req_times[i]
            while heap and heap[0][0] <= t_req:
                _, free_z, is_repo = heappop(heap)
                idle[free_z] += 1
                if is_repo:
                    busy_reposition -= 1
                else:
                    busy_trip -= 1

            orig = req_origins[i]
            match = dispatch_fn(orig, idle, env)
            if match is None:
                unserved += 1
                day_unserved[d_idx] += 1
                continue

            car_idx, t_pickup = match
            idle[car_idx] -= 1
            dest = req_dests[i]
            t_trip = travel_time[orig][dest]
            t_total = t_pickup + t_trip
            heappush(heap, (t_req + t_total, dest, False))
            busy_trip += 1

            served += 1
            deadhead_min += t_pickup
            active_min += t_total
            waits_append(t_pickup)

            day_served[d_idx] += 1
            day_deadhead[d_idx] += t_pickup
            day_active[d_idx] += t_total
            d_waits_append(t_pickup)

        boundary_t = (h + 1) * 60.0
        while heap and heap[0][0] <= boundary_t:
            _, free_z, is_repo = heappop(heap)
            idle[free_z] += 1
            if is_repo:
                busy_reposition -= 1
            else:
                busy_trip -= 1

        if sum(idle) + busy_trip + busy_reposition != fleet_size:
            raise AssertionError("fleet conservation violated at hour boundary")

        if reposition_fn is not None and h + 1 < trace.n_hours:
            target_d_idx = hour_day_idx[h + 1]
            moves = reposition_fn(h, boundary_t, idle, env)
            for from_idx, to_idx, t_move in moves:
                if idle[from_idx] <= 0:
                    raise ValueError(f"cannot reposition from empty zone {from_idx}")
                if t_move < 0.0:
                    raise ValueError("reposition travel time must be non-negative")
                idle[from_idx] -= 1
                heappush(heap, (boundary_t + t_move, to_idx, True))
                busy_reposition += 1
                reposition_count += 1
                reposition_min += t_move
                deadhead_min += t_move
                active_min += t_move
                day_deadhead[target_d_idx] += t_move
                day_active[target_d_idx] += t_move

            if sum(idle) + busy_trip + busy_reposition != fleet_size:
                raise AssertionError("fleet conservation violated after reposition")

    total_requests = len(req_times)
    if served + unserved != total_requests:
        raise AssertionError("trip conservation violated")
    if sum(idle) + busy_trip + busy_reposition != fleet_size:
        raise AssertionError("fleet conservation violated at end of run")

    if waits:
        waits_arr = np.asarray(waits, dtype=np.float64)
        wait_mean_min = float(waits_arr.mean())
        wait_p90_min = float(np.percentile(waits_arr, 90))
    else:
        wait_mean_min = float("nan")
        wait_p90_min = float("nan")

    daily_metrics: list[dict[str, float | int | str]] = []
    for d_idx, day in enumerate(trace.day_labels):
        d_s = day_served[d_idx]
        d_u = day_unserved[d_idx]
        d_tot = d_s + d_u
        d_w = day_waits[d_idx]
        if d_w:
            d_w_arr = np.asarray(d_w, dtype=np.float64)
            d_w_mean = float(d_w_arr.mean())
            d_w_p90 = float(np.percentile(d_w_arr, 90))
        else:
            d_w_mean = float("nan")
            d_w_p90 = float("nan")
        daily_metrics.append(
            {
                "day": day,
                "total_requests": d_tot,
                "served": d_s,
                "unserved": d_u,
                "service_rate": _kpi_ratio(float(d_s), float(d_tot)),
                "wait_mean_min": d_w_mean,
                "wait_p90_min": d_w_p90,
                "deadhead_min": day_deadhead[d_idx],
                "active_min": day_active[d_idx],
                "deadhead_ratio": _kpi_ratio(day_deadhead[d_idx], day_active[d_idx]),
            }
        )

    return SimResult(
        fleet_size=fleet_size,
        total_requests=total_requests,
        served=served,
        unserved=unserved,
        service_rate=_kpi_ratio(float(served), float(total_requests)),
        wait_mean_min=wait_mean_min,
        wait_p90_min=wait_p90_min,
        deadhead_ratio=_kpi_ratio(deadhead_min, active_min),
        deadhead_min=deadhead_min,
        active_min=active_min,
        reposition_count=reposition_count,
        reposition_min=reposition_min,
        daily_metrics=daily_metrics,
    )
