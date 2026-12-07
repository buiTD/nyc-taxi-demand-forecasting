"""Gradient check and sklearn parity for the closed-form NumPy Ridge."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.models.ridge_numpy import RidgeNumPy, ridge_loss_gradient

ALPHA = 1.0


def _fixture() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 6))
    w_true = rng.normal(size=6)
    y = X @ w_true + 0.7 + rng.normal(scale=0.1, size=60)
    return X.astype(np.float64), y.astype(np.float64)


def _standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std


def test_finite_difference_gradient() -> None:
    X, y = _fixture()
    Xz = _standardize(X)
    rng = np.random.default_rng(7)
    coef = rng.normal(size=6)
    intercept = 0.3

    _, grad_coef, grad_intercept = ridge_loss_gradient(Xz, y, coef, intercept, ALPHA)

    eps = 1e-6
    fd_coef = np.empty_like(coef)
    for j in range(coef.size):
        up = coef.copy()
        up[j] += eps
        down = coef.copy()
        down[j] -= eps
        loss_up = ridge_loss_gradient(Xz, y, up, intercept, ALPHA)[0]
        loss_down = ridge_loss_gradient(Xz, y, down, intercept, ALPHA)[0]
        fd_coef[j] = (loss_up - loss_down) / (2 * eps)
    fd_intercept = (
        ridge_loss_gradient(Xz, y, coef, intercept + eps, ALPHA)[0]
        - ridge_loss_gradient(Xz, y, coef, intercept - eps, ALPHA)[0]
    ) / (2 * eps)

    rel_coef = np.linalg.norm(fd_coef - grad_coef) / max(
        np.linalg.norm(grad_coef), 1e-12
    )
    rel_intercept = abs(fd_intercept - grad_intercept) / max(abs(grad_intercept), 1e-12)
    assert rel_coef < 1e-6
    assert rel_intercept < 1e-6


def test_parity_with_sklearn() -> None:
    X, y = _fixture()
    Xz = _standardize(X)

    model = RidgeNumPy(alpha=ALPHA).fit(X, y)
    sk = Ridge(alpha=ALPHA, fit_intercept=True).fit(Xz, y)

    assert np.max(np.abs(model.coef_ - sk.coef_)) < 1e-6
    assert abs(model.intercept_ - sk.intercept_) < 1e-8

    loss_np = ridge_loss_gradient(Xz, y, model.coef_, model.intercept_, ALPHA)[0]
    loss_sk = ridge_loss_gradient(Xz, y, sk.coef_, sk.intercept_, ALPHA)[0]
    assert abs(loss_np - loss_sk) < 1e-8

    np.testing.assert_allclose(model.predict(X), sk.predict(Xz), atol=1e-8)


def test_zero_std_column_is_safe() -> None:
    X, y = _fixture()
    X[:, 2] = 5.0

    model = RidgeNumPy(alpha=ALPHA).fit(X, y)

    assert model.x_std_[2] == 1.0
    assert np.isfinite(model.predict(X)).all()


def test_non_positive_alpha_raises() -> None:
    with pytest.raises(ValueError):
        RidgeNumPy(alpha=0.0)
