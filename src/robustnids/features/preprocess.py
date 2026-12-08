"""Feature sets and the preprocessing pipeline shared by all models.

Every learned statistic (imputation medians, scaling parameters, port
categories) is fitted on the training partition only, inside a scikit-learn
pipeline, and then applied unchanged to validation and test data. The only
steps that run before fitting are stateless per-row corrections.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from robustnids.adversarial.perturb import INVARIANT_COLUMNS
from robustnids.data.cicids2017 import FLOW_FEATURE_COLUMNS

# Header lengths below zero are a known flow-exporter defect (audit, section 7).
_DEFECTIVE_IF_NEGATIVE = ("fwd_header_length", "bwd_header_length")

SERVICE_COLUMNS: tuple[str, ...] = ("dst_port", "protocol")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # Flow statistics only: what the traffic did, not which service it targeted.
    "behavioural": FLOW_FEATURE_COLUMNS,
    # Adds the destination service, so a model may also learn which ports are attacked.
    "service_aware": FLOW_FEATURE_COLUMNS + SERVICE_COLUMNS,
    # Only the flow statistics the threat model's attacker cannot change
    # (docs/DEFENCES.md, D3: feature hardening).
    "invariant": INVARIANT_COLUMNS,
}

# Ports seen in fewer than this share of training flows are grouped together.
_MIN_PORT_FREQUENCY = 0.001


def feature_columns(feature_set: str) -> tuple[str, ...]:
    try:
        return FEATURE_SETS[feature_set]
    except KeyError:
        raise ValueError(
            f"Unknown feature set {feature_set!r}; choose from {sorted(FEATURE_SETS)}"
        ) from None


def clean_flow_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Mark undefined values as missing; each row is handled independently.

    Infinite rates (zero-duration flows) and negative header lengths become NaN,
    so the imputer fitted on training data can fill them.
    """
    cleaned = frame.replace([np.inf, -np.inf], np.nan)
    for column in _DEFECTIVE_IF_NEGATIVE:
        if column in cleaned:
            cleaned[column] = cleaned[column].mask(cleaned[column] < 0)
    return cleaned


def signed_log1p(values: np.ndarray) -> np.ndarray:
    """Compress heavy tails (durations up to ~1.2e8 us) while keeping sign."""
    return np.sign(values) * np.log1p(np.abs(values))


def build_preprocessor(feature_set: str, scaled: bool) -> ColumnTransformer:
    """Unfitted preprocessing for one feature set.

    ``scaled=True`` suits gradient-trained models (logistic regression, MLP):
    signed log, then standardisation, with ports one-hot encoded.
    ``scaled=False`` suits tree ensembles, which are invariant to monotone
    rescaling: only cleaning and imputation, with ports kept as numbers.
    """
    columns = feature_columns(feature_set)
    numeric = [c for c in columns if c not in SERVICE_COLUMNS]
    service = [c for c in columns if c in SERVICE_COLUMNS]

    numeric_steps = [
        (
            "clean",
            FunctionTransformer(clean_flow_features, feature_names_out="one-to-one"),
        ),
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scaled:
        numeric_steps += [
            (
                "log",
                FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
            ),
            ("scale", StandardScaler()),
        ]
    transformers = [("numeric", Pipeline(numeric_steps), numeric)]

    if service:
        encoder = (
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=_MIN_PORT_FREQUENCY,
                sparse_output=False,
            )
            if scaled
            else "passthrough"
        )
        transformers.append(("service", encoder, service))

    preprocessor = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return preprocessor.set_output(transform="pandas")
