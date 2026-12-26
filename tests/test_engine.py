"""Tests for the idle_count + heapq dispatch simulator engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.simulator.engine import (
    W_MAX_MIN,
    SimEnvironment,
    build_environment,
    init_fleet,
    nearest_greedy_dispatch,
    run_simulation,
    sample_trace,
)
from src.simulator.travel_matrix import HOUR_BUCKETS, TAU_INTRA_MIN


def _make_travel_df(matrix: dict[tuple[int, int], float]) -> pd.DataFrame:
    rows = [
        {"pu_zone_id": pu, "do_zone_id": do_, "median_min": med}
        for (pu, do_), med in matrix.items()
    ]
    return pd.DataFrame(rows)


def _make_dest_df(
    zone_ids: list[int],
    overrides: dict[tuple[int, str], dict[int, float]] | None = None,
) -> pd.DataFrame:
    overrides = overrides or {}
    rows = []
    for z in zone_ids:
        for b in HOUR_BUCKETS:
            dist = overrides.get((z, b), {z: 1.0})
            for d, p in dist.items():
                rows.append(
                    {
                        "pu_zone_id": z,
                        "hour_bucket": b,
                        "do_zone_id": d,
                        "prob": p,
                    }
                )
    return pd.DataFrame(rows)


def _make_env() -> SimEnvironment:
    """3-zone fixture with one sub-2-min inter-zone pair and one >15-min pair."""
    zone_ids = [1, 2, 3]
    matrix = {
        (1, 1): 8.0,
        (1, 2): 10.0,
        (1, 3): 20.0,
        (2, 1): 0.5,  # < TAU_INTRA_MIN (2.0): Option A must still check zone 1 first
        (2, 2): 6.0,
        (2, 3): 12.0,
        (3, 1): 20.0,  # > W_MAX_MIN (15.0): excluded from inbound lists
        (3, 2): 12.0,
        (3, 3): 7.0,
    }
    dest_df = _make_dest_df(zone_ids)
    dev_demand = pd.DataFrame({"zone_id": [1, 2, 3], "y": [10, 0, 0]})
    return build_environment(_make_travel_df(matrix), dest_df, dev_demand)


def test_init_fleet_conservation_and_hamilton() -> None:
    probs = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    for f in (0, 1, 7, 1000):
        counts = init_fleet(f, probs)
        assert sum(counts) == f
        assert all(c >= 0 for c in counts)
        assert counts == init_fleet(f, probs)

    # F = 3 -> quotas [1.5, 0.9, 0.6]; remainders [0.5, 0.9, 0.6] -> [1, 1, 1]
    assert init_fleet(3, probs) == [1, 1, 1]

    with pytest.raises(ValueError, match="non-negative"):
        init_fleet(-1, probs)


def test_build_environment_option_a_priority_and_cap() -> None:
    env = _make_env()
    assert env.w_max_min == W_MAX_MIN
    assert TAU_INTRA_MIN == 2.0

    # Zone index 0 corresponds to zone_id 1.
    assert env.inbound_pickup[0] == [(0, 2.0), (1, 0.5)]
    assert env.inbound_reposition[0] == [(1, 0.5)]
    # Zone index 2 (zone_id 3) is 20 min away from zone 1 -> excluded from both.
    assert all(c != 2 for c, _ in env.inbound_pickup[0])
    assert all(c != 2 for c, _ in env.inbound_reposition[0])


def test_sample_trace_conservation_determinism_and_buckets() -> None:
    zone_ids = [1, 2, 3]
    matrix = {(a, b): 5.0 for a in zone_ids for b in zone_ids}
    # Force all pickups from zone 1 in night_0_5 to go strictly to zone 2 (index 1),
    # with zero probability on index 0 (prefix) and index 2 (suffix).
    dest_df = _make_dest_df(
        zone_ids,
        overrides={
            (1, "night_0_5"): {1: 0.0, 2: 1.0, 3: 0.0},
            (2, "morning_peak_6_10"): {3: 1.0},
        },
    )
    dev_demand = pd.DataFrame({"zone_id": zone_ids, "y": [1, 1, 1]})
    env = build_environment(_make_travel_df(matrix), dest_df, dev_demand)

    demand_df = pd.DataFrame(
        [
            {"zone_id": 1, "ts": pd.Timestamp("2026-09-24 00:00:00"), "y": 1000},
            {"zone_id": 2, "ts": pd.Timestamp("2026-09-24 00:00:00"), "y": 0},
            {"zone_id": 3, "ts": pd.Timestamp("2026-09-24 00:00:00"), "y": 0},
            {"zone_id": 1, "ts": pd.Timestamp("2026-09-24 01:00:00"), "y": 5},
            {"zone_id": 2, "ts": pd.Timestamp("2026-09-24 01:00:00"), "y": 3},
            {"zone_id": 3, "ts": pd.Timestamp("2026-09-24 01:00:00"), "y": 2},
        ]
    )

    t1 = sample_trace(demand_df, env, seed=42)
    t2 = sample_trace(demand_df, env, seed=42)
    t3 = sample_trace(demand_df, env, seed=99)

    assert len(t1.req_times) == int(demand_df["y"].sum())
    assert t1.req_times == t2.req_times
    assert t1.req_origins == t2.req_origins
    assert t1.req_dests == t2.req_dests
    assert t1.hour_offsets == t2.hour_offsets
    assert t1.req_times != t3.req_times

    for h in range(t1.n_hours):
        s, e = t1.hour_offsets[h], t1.hour_offsets[h + 1]
        times_h = t1.req_times[s:e]
        assert all(h * 60.0 <= t < (h + 1) * 60.0 for t in times_h)
        assert times_h == sorted(times_h)

    # Hour 0 has 1,000 trips from zone 1 in night_0_5 -> 100% must land on index 1.
    h0_dests = t1.req_dests[t1.hour_offsets[0] : t1.hour_offsets[1]]
    assert set(h0_dests) == {1}


def test_run_simulation_timing_and_cap() -> None:
    env = _make_env()
    # 1 car starts at zone 0 (zone_id 1).
    # Trip 0 at t=0.0: zone 0 -> zone 0 (wait 2.0, trip 8.0 -> free at 10.0 at zone 0)
    # Trip 1 at t=9.9: zone 0 -> zone 0 (car busy until 10.0 -> unserved)
    # Trip 2 at t=10.0: zone 0 -> zone 2 (wait 2.0, trip 20.0 -> free at 32.0 at zone 2)
    # Trip 3 at t=40.0: zone 0 -> zone 0 (only car is at zone 2, 20 min away > 15 -> unserved)
    from src.simulator.engine import TripTrace

    trace = TripTrace(
        seed=0,
        n_hours=1,
        day_labels=["2026-09-24"],
        hour_day_idx=[0],
        hour_offsets=[0, 4],
        req_times=[0.0, 9.9, 10.0, 40.0],
        req_origins=[0, 0, 0, 0],
        req_dests=[0, 0, 2, 0],
    )
    res = run_simulation(env, trace, fleet_size=1, dispatch_fn=nearest_greedy_dispatch)

    assert res.total_requests == 4
    assert res.served == 2
    assert res.unserved == 2
    assert res.service_rate == pytest.approx(0.5)
    assert res.wait_mean_min == pytest.approx(2.0)
    assert res.wait_p90_min == pytest.approx(2.0)
    assert res.deadhead_min == pytest.approx(4.0)
    assert res.active_min == pytest.approx(32.0)
    assert res.deadhead_ratio == pytest.approx(4.0 / 32.0)


def test_run_simulation_hand_calculated_kpis_and_daily() -> None:
    from src.simulator.engine import TripTrace

    # 1 car starts at zone 0 (zone_id 1).
    # Day 0, hour 0:
    #   t=0.0: orig 0 -> dest 1 (wait 2.0, trip 8.0 -> free at 10.0 at zone 1)
    #   t=5.0: orig 0 -> dest 0 (busy -> unserved)
    # Day 1, hour 1:
    #   t=60.0: orig 0 -> dest 0 (car at zone 1 -> wait 10.0, trip 10.0)
    matrix = {
        (1, 1): 10.0,
        (1, 2): 8.0,
        (2, 1): 10.0,
        (2, 2): 10.0,
    }
    env2 = build_environment(
        _make_travel_df(matrix),
        _make_dest_df([1, 2]),
        pd.DataFrame({"zone_id": [1, 2], "y": [10, 0]}),
    )
    trace = TripTrace(
        seed=0,
        n_hours=2,
        day_labels=["2026-09-24", "2026-09-25"],
        hour_day_idx=[0, 1],
        hour_offsets=[0, 2, 3],
        req_times=[0.0, 5.0, 60.0],
        req_origins=[0, 0, 0],
        req_dests=[1, 0, 0],
    )
    res = run_simulation(env2, trace, fleet_size=1, dispatch_fn=nearest_greedy_dispatch)

    assert res.total_requests == 3
    assert res.served == 2
    assert res.unserved == 1
    assert res.service_rate == pytest.approx(2 / 3)
    assert res.wait_mean_min == pytest.approx(6.0)
    assert res.wait_p90_min == pytest.approx(float(np.percentile([2.0, 10.0], 90)))
    assert res.deadhead_min == pytest.approx(12.0)
    assert res.active_min == pytest.approx(30.0)
    assert res.deadhead_ratio == pytest.approx(12.0 / 30.0)

    assert sum(d["served"] for d in res.daily_metrics) == res.served
    assert sum(d["unserved"] for d in res.daily_metrics) == res.unserved
    assert sum(d["total_requests"] for d in res.daily_metrics) == res.total_requests
    assert sum(d["deadhead_min"] for d in res.daily_metrics) == pytest.approx(
        res.deadhead_min
    )
    assert sum(d["active_min"] for d in res.daily_metrics) == pytest.approx(
        res.active_min
    )


def test_reposition_hook_locks_vehicle_and_counts_deadhead() -> None:
    from src.simulator.engine import TripTrace

    matrix = {(a, b): 8.0 for a in (1, 2) for b in (1, 2)}
    matrix[(1, 1)] = 5.0
    matrix[(2, 2)] = 5.0
    env = build_environment(
        _make_travel_df(matrix),
        _make_dest_df([1, 2]),
        pd.DataFrame({"zone_id": [1, 2], "y": [10, 0]}),
    )

    def move_once(
        hour_idx: int,
        boundary_t: float,
        idle: list[int],
        _env: SimEnvironment,
    ) -> list[tuple[int, int, float]]:
        if hour_idx == 0 and idle[0] > 0:
            return [(0, 1, 8.0)]
        return []

    # Hour 0 has no trips; at t=60.0 car moves 0 -> 1 taking 8.0 min (free at 68.0).
    # Hour 1: request at t=65.0 in zone 1 (car still moving -> unserved),
    #         request at t=68.0 in zone 1 (car arrived -> served with wait 2.0, trip 5.0).
    trace = TripTrace(
        seed=0,
        n_hours=2,
        day_labels=["2026-09-24"],
        hour_day_idx=[0, 0],
        hour_offsets=[0, 0, 2],
        req_times=[65.0, 68.0],
        req_origins=[1, 1],
        req_dests=[1, 1],
    )
    res = run_simulation(
        env,
        trace,
        fleet_size=1,
        dispatch_fn=nearest_greedy_dispatch,
        reposition_fn=move_once,
    )

    assert res.reposition_count == 1
    assert res.reposition_min == pytest.approx(8.0)
    assert res.served == 1
    assert res.unserved == 1
    assert res.deadhead_min == pytest.approx(10.0)  # 8.0 reposition + 2.0 pickup
    assert res.active_min == pytest.approx(15.0)  # 8.0 + 2.0 + 5.0
    assert res.deadhead_ratio == pytest.approx(10.0 / 15.0)


def test_zero_denominator_edge_cases() -> None:
    from src.simulator.engine import TripTrace

    env = _make_env()
    trace = TripTrace(
        seed=0,
        n_hours=1,
        day_labels=["2026-09-24"],
        hour_day_idx=[0],
        hour_offsets=[0, 2],
        req_times=[1.0, 2.0],
        req_origins=[0, 0],
        req_dests=[0, 0],
    )
    res_zero_fleet = run_simulation(
        env, trace, fleet_size=0, dispatch_fn=nearest_greedy_dispatch
    )
    assert res_zero_fleet.served == 0
    assert res_zero_fleet.unserved == 2
    assert res_zero_fleet.service_rate == 0.0
    assert math.isnan(res_zero_fleet.wait_mean_min)
    assert math.isnan(res_zero_fleet.wait_p90_min)
    assert math.isnan(res_zero_fleet.deadhead_ratio)

    empty_trace = TripTrace(
        seed=0,
        n_hours=1,
        day_labels=["2026-09-24"],
        hour_day_idx=[0],
        hour_offsets=[0, 0],
        req_times=[],
        req_origins=[],
        req_dests=[],
    )
    res_empty = run_simulation(
        env, empty_trace, fleet_size=3, dispatch_fn=nearest_greedy_dispatch
    )
    assert res_empty.total_requests == 0
    assert res_empty.served == 0
    assert res_empty.unserved == 0
    assert math.isnan(res_empty.service_rate)
    assert math.isnan(res_empty.wait_mean_min)
    assert math.isnan(res_empty.wait_p90_min)
    assert math.isnan(res_empty.deadhead_ratio)


def test_load_environment_filters_heldout(tmp_path) -> None:
    from src.simulator.engine import load_environment

    travel_path = tmp_path / "travel.parquet"
    dest_path = tmp_path / "dest.parquet"
    demand_path = tmp_path / "demand.parquet"

    _make_travel_df({(a, b): 5.0 for a in (1, 2) for b in (1, 2)}).to_parquet(
        travel_path, index=False
    )
    _make_dest_df([1, 2]).to_parquet(dest_path, index=False)
    # Zone 1 has 10 pickups before heldout_start; zone 2 has 999 AT/AFTER heldout_start.
    # If the filter used <= or dropped WHERE, init_zone_probs would leak zone 2.
    pd.DataFrame(
        [
            {"zone_id": 1, "ts": pd.Timestamp("2026-09-16 23:00:00"), "y": 10},
            {"zone_id": 2, "ts": pd.Timestamp("2026-09-17 00:00:00"), "y": 999},
        ]
    ).to_parquet(demand_path, index=False)

    env = load_environment(
        travel_path, dest_path, demand_path, heldout_start="2026-09-17 00:00:00"
    )
    assert env.init_zone_probs.tolist() == pytest.approx([1.0, 0.0])


def test_sample_trace_rejects_gap_and_reposition_rejects_empty() -> None:
    from src.simulator.engine import TripTrace

    env = _make_env()
    gap_df = pd.DataFrame(
        [
            {"zone_id": 1, "ts": pd.Timestamp("2026-09-24 00:00:00"), "y": 1},
            {"zone_id": 1, "ts": pd.Timestamp("2026-09-24 02:00:00"), "y": 1},
        ]
    )
    with pytest.raises(ValueError, match="contiguous"):
        sample_trace(gap_df, env, seed=0)

    trace = TripTrace(
        seed=0,
        n_hours=2,
        day_labels=["2026-09-24"],
        hour_day_idx=[0, 0],
        hour_offsets=[0, 0, 0],
        req_times=[],
        req_origins=[],
        req_dests=[],
    )
    with pytest.raises(ValueError, match="empty zone"):
        run_simulation(
            env,
            trace,
            fleet_size=0,
            dispatch_fn=nearest_greedy_dispatch,
            reposition_fn=lambda h, t, idle, _e: [(0, 1, 5.0)],
        )


def test_reposition_charges_target_hour_day() -> None:
    from src.simulator.engine import TripTrace

    env = _make_env()
    trace = TripTrace(
        seed=0,
        n_hours=2,
        day_labels=["2026-09-24", "2026-09-25"],
        hour_day_idx=[0, 1],
        hour_offsets=[0, 0, 0],
        req_times=[],
        req_origins=[],
        req_dests=[],
    )
    res = run_simulation(
        env,
        trace,
        fleet_size=1,
        dispatch_fn=nearest_greedy_dispatch,
        reposition_fn=lambda h, t, idle, _e: [(0, 1, 7.0)] if h == 0 else [],
    )
    assert res.daily_metrics[0]["deadhead_min"] == pytest.approx(0.0)
    assert res.daily_metrics[1]["deadhead_min"] == pytest.approx(7.0)
    assert res.daily_metrics[1]["active_min"] == pytest.approx(7.0)
