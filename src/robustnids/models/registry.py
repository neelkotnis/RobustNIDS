"""Model definitions: each model is preprocessing plus a classifier in one pipeline.

Keeping preprocessing inside the pipeline guarantees it is fitted on exactly the
data the classifier is fitted on, the training partition, and nothing else.

Class imbalance is handled the same way for every model: balanced sample
weights, passed at fit time (see ``balanced_sample_weight``), rather than
resampling or per-library class-weight options.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from robustnids.features.preprocess import build_preprocessor
from robustnids.models.mlp import TorchMLPClassifier
from robustnids.models.numpy_logreg import NumpyLogisticRegression

CLASSIFIER_STEP = "classifier"


def _numpy_logreg(seed: int) -> NumpyLogisticRegression:
    # Newton's method is deterministic, so the seed has no effect.
    return NumpyLogisticRegression()


def _logreg(seed: int) -> LogisticRegression:
    return LogisticRegression(max_iter=1000, random_state=seed)


def _random_forest(seed: int) -> RandomForestClassifier:
    # Each tree sees half the training rows: similar accuracy, half the
    # training time and memory on 1.4 million flows.
    return RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        max_samples=0.5,
        n_jobs=-1,
        random_state=seed,
    )


def _xgboost(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )


def _mlp(seed: int) -> TorchMLPClassifier:
    return TorchMLPClassifier(random_state=seed)


# name -> (classifier factory, whether the model needs scaled inputs)
MODELS: dict[str, tuple[Callable[[int], object], bool]] = {
    "numpy_logreg": (_numpy_logreg, True),
    "logreg": (_logreg, True),
    "random_forest": (_random_forest, False),
    "xgboost": (_xgboost, False),
    "mlp": (_mlp, True),
}


def build_model(name: str, feature_set: str, seed: int) -> Pipeline:
    try:
        factory, scaled = MODELS[name]
    except KeyError:
        raise ValueError(
            f"Unknown model {name!r}; choose from {sorted(MODELS)}"
        ) from None
    return Pipeline(
        [
            ("preprocess", build_preprocessor(feature_set, scaled=scaled)),
            (CLASSIFIER_STEP, factory(seed)),
        ]
    )


def balanced_sample_weight(is_attack: np.ndarray) -> np.ndarray:
    """Weights giving benign and attack flows equal total weight (mean weight 1)."""
    is_attack = np.asarray(is_attack, dtype=bool)
    n = len(is_attack)
    attacks = int(is_attack.sum())
    if attacks in (0, n):
        raise ValueError("Training data must contain both benign and attack flows")
    return np.where(is_attack, n / (2 * attacks), n / (2 * (n - attacks)))


def fit_model(model: Pipeline, features, is_attack: np.ndarray) -> Pipeline:
    weights = balanced_sample_weight(is_attack)
    return model.fit(
        features,
        np.asarray(is_attack, dtype=int),
        **{f"{CLASSIFIER_STEP}__sample_weight": weights},
    )
