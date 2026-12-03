"""Rolling-origin temporal splits counted back from the end of the data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

HELDOUT_DAYS = 14
FOLD_DAYS = 7


@dataclass(frozen=True)
class Fold:
    """Half-open train/eval windows for one expanding-window fold."""

    train_start: datetime
    train_end: datetime
    eval_start: datetime
    eval_end: datetime


@dataclass(frozen=True)
class Split:
    """Development folds plus the locked final held-out window."""

    start: datetime
    heldout_start: datetime
    end: datetime
    folds: tuple[Fold, ...]


def rolling_origin_split(start: datetime, end: datetime, n_folds: int = 4) -> Split:
    """Build expanding folds immediately before a final held-out window.

    ``train_end`` is exclusive and equals ``eval_start``, so the first target
    hour of a fold is never included in training.
    """
    if end <= start:
        raise ValueError("end must be after start")
    if n_folds < 1:
        raise ValueError("n_folds must be positive")

    heldout_start = end - timedelta(days=HELDOUT_DAYS)
    cv_start = heldout_start - timedelta(days=n_folds * FOLD_DAYS)
    if cv_start <= start:
        raise ValueError("not enough history for held-out and CV folds")

    folds = []
    for i in range(n_folds):
        eval_start = cv_start + timedelta(days=i * FOLD_DAYS)
        folds.append(
            Fold(
                train_start=start,
                train_end=eval_start,
                eval_start=eval_start,
                eval_end=eval_start + timedelta(days=FOLD_DAYS),
            )
        )
    return Split(start=start, heldout_start=heldout_start, end=end, folds=tuple(folds))
