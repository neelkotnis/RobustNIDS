"""Logistic regression written from scratch with NumPy, trained by Newton's method.

An educational baseline that makes every step of training explicit, and is
checked against scikit-learn in the tests.

Model. For a flow with features x, the predicted attack probability is
p = sigmoid(w·x + b).

Objective. Training minimises the sample-weighted binary cross-entropy plus an
L2 penalty on the weights (not the bias):

    L(w, b) = (1/n) Σ_i s_i [-y_i log p_i - (1 - y_i) log(1 - p_i)] + (λ/2)||w||²

where s_i are sample weights (used to balance benign and attack flows).

Gradient. With r_i = s_i (p_i - y_i):

    ∂L/∂w = (1/n) Xᵀ r + λ w,        ∂L/∂b = (1/n) Σ_i r_i

Hessian. With h_i = s_i p_i (1 - p_i) and X̃ = [X, 1] (a column of ones for b):

    H = (1/n) X̃ᵀ diag(h) X̃ + λ I   (λ applied to the weight block only)

Newton's method. Each iteration solves H Δ = g and moves to θ - αΔ, where
θ = (w, b), g is the gradient and α is the largest step in 1, 1/2, 1/4, ...
that decreases the loss sufficiently (a backtracking line search). Because the
objective is convex, this converges to the unique optimum, typically in about
ten iterations. Plain gradient descent was tried first and stalled far from the
optimum: flow features are strongly correlated, which leaves directions in
which the loss is almost flat, and only curvature information (the Hessian)
moves efficiently along them.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

_CHUNK = 200_000  # rows per block when accumulating the Hessian, to bound memory


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return np.exp(-np.logaddexp(0.0, -z))


def loss_and_gradients(
    weights: np.ndarray,
    bias: float,
    features: np.ndarray,
    targets: np.ndarray,
    sample_weight: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray, float]:
    """Loss and its gradients with respect to the weights and the bias."""
    logits = features @ weights + bias
    # -y log p - (1-y) log(1-p), written in a form that never overflows.
    per_sample = np.logaddexp(0.0, logits) - targets * logits
    n = len(targets)
    loss = float(np.sum(sample_weight * per_sample) / n + 0.5 * l2 * weights @ weights)
    residual = sample_weight * (sigmoid(logits) - targets)
    weight_gradient = features.T @ residual / n + l2 * weights
    bias_gradient = float(residual.sum() / n)
    return loss, weight_gradient, bias_gradient


def hessian(
    weights: np.ndarray,
    bias: float,
    features: np.ndarray,
    sample_weight: np.ndarray,
    l2: float,
) -> np.ndarray:
    """Hessian over (weights, bias), accumulated in row blocks to bound memory."""
    n, d = features.shape
    result = np.zeros((d + 1, d + 1))
    for start in range(0, n, _CHUNK):
        block = features[start : start + _CHUNK]
        p = sigmoid(block @ weights + bias)
        h = sample_weight[start : start + _CHUNK] * p * (1 - p)
        augmented = np.column_stack([block, np.ones(len(block))])
        result += augmented.T @ (augmented * h[:, None])
    result /= n
    result[:d, :d] += l2 * np.eye(d)
    return result


class NumpyLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression trained by Newton's method with line search."""

    def __init__(self, l2: float = 1e-6, max_iter: int = 50, tol: float = 1e-8) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y, sample_weight=None):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("NumpyLogisticRegression needs exactly two classes")
        targets = (y == self.classes_[1]).astype(np.float64)
        weights_per_sample = (
            np.ones(len(targets))
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )

        d = X.shape[1]
        coef, intercept = np.zeros(d), 0.0
        self.loss_history_: list[float] = []
        for iteration in range(self.max_iter + 1):
            loss, grad_w, grad_b = loss_and_gradients(
                coef, intercept, X, targets, weights_per_sample, self.l2
            )
            self.loss_history_.append(loss)
            gradient = np.append(grad_w, grad_b)
            self.gradient_norm_ = float(np.abs(gradient).max())
            if self.gradient_norm_ < self.tol or iteration == self.max_iter:
                break
            step = np.linalg.solve(
                hessian(coef, intercept, X, weights_per_sample, self.l2), gradient
            )
            coef, intercept = self._line_search(
                coef, intercept, step, gradient, loss, X, targets, weights_per_sample
            )
        self.coef_, self.intercept_ = coef, intercept
        self.n_iter_ = iteration
        return self

    def _line_search(self, coef, intercept, step, gradient, loss, X, y, s):
        """Halve the step until the loss decreases enough (Armijo condition)."""
        size = 1.0
        while size > 1e-10:
            new_coef = coef - size * step[:-1]
            new_intercept = intercept - size * step[-1]
            new_loss = loss_and_gradients(new_coef, new_intercept, X, y, s, self.l2)[0]
            if new_loss <= loss - 1e-4 * size * gradient @ step:
                return new_coef, new_intercept
            size /= 2
        return coef, intercept

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, dtype=np.float64, reset=False)
        attack = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - attack, attack])

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]
