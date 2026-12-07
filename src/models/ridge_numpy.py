"""Closed-form Ridge on a float64 Gram matrix; no sklearn import in src."""

from __future__ import annotations

import numpy as np


def ridge_loss_gradient(
    X: np.ndarray,
    y: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    alpha: float,
) -> tuple[float, np.ndarray, float]:
    """Return J, dJ/dcoef, dJ/dintercept for standardized design matrix X.

    J = 1/(2m)||Xw + b - y||^2 + alpha/(2m)||w||^2; intercept is not penalized.
    """
    m = X.shape[0]
    resid = X @ coef + intercept - y
    loss = (resid @ resid + alpha * (coef @ coef)) / (2 * m)
    grad_coef = (X.T @ resid + alpha * coef) / m
    grad_intercept = float(resid.sum() / m)
    return float(loss), grad_coef, grad_intercept


class RidgeNumPy:
    """Ridge via the normal equations, matching sklearn.Ridge(alpha=alpha).

    Features are z-scored with train-only mean/std (zero std -> 1). The solve
    runs on the centered standardized matrix in float64.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeNumPy:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_[self.x_std_ == 0] = 1.0
        Xz = (X - self.x_mean_) / self.x_std_

        y_mean = y.mean()
        Xc = Xz - Xz.mean(axis=0)
        yc = y - y_mean
        gram = Xc.T @ Xc + self.alpha * np.eye(Xc.shape[1])
        self.coef_ = np.linalg.solve(gram, Xc.T @ yc)
        self.intercept_ = float(y_mean - Xz.mean(axis=0) @ self.coef_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xz = (X - self.x_mean_) / self.x_std_
        return Xz @ self.coef_ + self.intercept_
