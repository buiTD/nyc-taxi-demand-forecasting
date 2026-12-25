"""Fixed-protocol learning curve: train k weeks immediately before Fold 4."""

from __future__ import annotations

from datetime import datetime, timedelta

BASE_WEEKS = (2, 3, 4, 6)


def max_full_weeks(clean_start: datetime, eval_start: datetime) -> int:
    """Number of whole weeks of warm-up-free history before the eval window."""
    return (eval_start - clean_start).days // 7


def learning_curve_weeks(
    clean_start: datetime, eval_start: datetime, base: tuple[int, ...] = BASE_WEEKS
) -> list[int]:
    """Base week counts capped at k_max, plus k_max itself, sorted unique."""
    k_max = max_full_weeks(clean_start, eval_start)
    return sorted({k for k in base if k <= k_max} | {k_max})


def train_window(eval_start: datetime, k_weeks: int) -> tuple[datetime, datetime]:
    """Half-open train window of k weeks ending at the eval start."""
    return eval_start - timedelta(weeks=k_weeks), eval_start
