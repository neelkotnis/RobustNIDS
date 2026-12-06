"""Logistic regression written from scratch with NumPy.

An educational baseline: it makes every step of training explicit and is
checked against scikit-learn's implementation in the tests.

For a flow with features x, the model predicts p = sigmoid(w·x + b), the
probability that the flow is an attack. Training minimises the weighted binary
cross-entropy plus an L2 penalty:

    L(w, b) = (1/n) Σ_i s_i [-y_i log p_i - (1 - y_i) log(1 - p_i)] + (λ/2)||w||²

whose gradients are

    ∂L/∂w = (1/n) Xᵀ (s ⊙ (p - y)) + λ w,      ∂L/∂b = (1/n) Σ_i s_i (p_i - y_i)

where s are per-sample weights (used to balance benign and attack flows).
Parameters are updated by mini-batch gradient descent.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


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


class NumpyLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression trained by mini-batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.5,
        max_epochs: int = 30,
        batch_size: int = 8192,
        l2: float = 1e-6,
        tol: float = 1e-6,
        random_state: int = 0,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.tol = tol
        self.random_state = random_state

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

        rng = np.random.default_rng(self.random_state)
        self.coef_ = np.zeros(X.shape[1])
        self.intercept_ = 0.0
        self.loss_history_: list[float] = []
        for _ in range(self.max_epochs):
            order = rng.permutation(len(targets))
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                _, grad_w, grad_b = loss_and_gradients(
                    self.coef_,
                    self.intercept_,
                    X[batch],
                    targets[batch],
                    weights_per_sample[batch],
                    self.l2,
                )
                self.coef_ -= self.learning_rate * grad_w
                self.intercept_ -= self.learning_rate * grad_b
            loss, _, _ = loss_and_gradients(
                self.coef_, self.intercept_, X, targets, weights_per_sample, self.l2
            )
            self.loss_history_.append(loss)
            if len(self.loss_history_) > 1 and (
                self.loss_history_[-2] - loss < self.tol
            ):
                break
        self.n_epochs_ = len(self.loss_history_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, dtype=np.float64, reset=False)
        attack = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - attack, attack])

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]
