"""Multilayer perceptron in PyTorch, exposed as a scikit-learn estimator.

Architecture: fully connected layers with ReLU activations and dropout, ending
in a single logit; the attack probability is sigmoid(logit). Training minimises
the sample-weighted binary cross-entropy with Adam and weight decay.

Early stopping holds out a random share of the *training* rows, stops when their
loss has not improved for ``patience`` epochs, and restores the best weights.
The split's validation partition is never touched during fitting; it remains
reserved for choosing operating thresholds.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data
from torch import nn

_PREDICT_BATCH = 65_536


def build_network(
    n_features: int, hidden_sizes: tuple[int, ...], dropout: float
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_features
    for size in hidden_sizes:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 2048,
        max_epochs: int = 20,
        patience: int = 3,
        early_stopping_fraction: float = 0.1,
        random_state: int = 0,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.early_stopping_fraction = early_stopping_fraction
        self.random_state = random_state

    def _weighted_loss(
        self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        logits = self.model_(X).squeeze(1)
        losses = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        )
        return (losses * w).sum() / w.sum()

    def fit(self, X, y, sample_weight=None):
        X, y = validate_data(self, X, y, dtype=np.float32)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("TorchMLPClassifier needs exactly two classes")
        targets = (y == self.classes_[1]).astype(np.float32)
        weights = (
            np.ones(len(targets), dtype=np.float32)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float32)
        )

        rng = np.random.default_rng(self.random_state)
        torch.manual_seed(self.random_state)
        order = rng.permutation(len(targets))
        n_holdout = max(1, int(len(order) * self.early_stopping_fraction))
        holdout, train = order[:n_holdout], order[n_holdout:]
        tensors = [torch.from_numpy(a) for a in (X, targets, weights)]
        X_t, y_t, w_t = tensors
        holdout_t = torch.from_numpy(holdout)

        self.model_ = build_network(X.shape[1], tuple(self.hidden_sizes), self.dropout)
        optimiser = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.train_loss_history_: list[float] = []
        self.holdout_loss_history_: list[float] = []
        best_loss, best_state, stale = float("inf"), None, 0

        for _ in range(self.max_epochs):
            self.model_.train()
            rng.shuffle(train)
            epoch_losses = []
            for start in range(0, len(train), self.batch_size):
                batch = torch.from_numpy(train[start : start + self.batch_size])
                optimiser.zero_grad()
                loss = self._weighted_loss(X_t[batch], y_t[batch], w_t[batch])
                loss.backward()
                optimiser.step()
                epoch_losses.append(loss.item())
            self.train_loss_history_.append(float(np.mean(epoch_losses)))

            self.model_.eval()
            with torch.no_grad():
                holdout_loss = self._weighted_loss(
                    X_t[holdout_t], y_t[holdout_t], w_t[holdout_t]
                ).item()
            self.holdout_loss_history_.append(holdout_loss)
            if holdout_loss < best_loss:
                best_loss, stale = holdout_loss, 0
                best_state = copy.deepcopy(self.model_.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.n_epochs_ = len(self.holdout_loss_history_)
        self.best_holdout_loss_ = best_loss
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "model_")
        X = validate_data(self, X, dtype=np.float32, reset=False)
        parts = []
        with torch.no_grad():
            for start in range(0, len(X), _PREDICT_BATCH):
                logits = self.model_(
                    torch.from_numpy(X[start : start + _PREDICT_BATCH])
                )
                parts.append(torch.sigmoid(logits).squeeze(1).numpy())
        attack = np.concatenate(parts).astype(np.float64)
        return np.column_stack([1 - attack, attack])

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]
