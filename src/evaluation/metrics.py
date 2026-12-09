"""Demand forecast metrics with non-negative prediction clipping."""

from __future__ import annotations

import numpy as np


def _prepare(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return true, pred


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error; NaN when total actual demand is zero."""
    true, pred = _prepare(y_true, y_pred)
    total = true.sum()
    if total == 0:
        return float("nan")
    return float(np.abs(true - pred).sum() / total)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error after clipping predictions to zero."""
    true, pred = _prepare(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.abs(true - pred).mean())


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error (prediction minus actual) after clipping."""
    true, pred = _prepare(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float((pred - true).mean())


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error after clipping; supplement, not the headline."""
    true, pred = _prepare(y_true, y_pred)
    if true.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((true - pred) ** 2)))
