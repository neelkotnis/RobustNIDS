"""Experiment configuration files, written in TOML.

Example (``configs/experiments/E01_time_block_baselines.toml``)::

    id = "E01"
    title = "Baseline detection on the time-block split"
    research_question = "RQ1"
    splits = ["time_block"]
    feature_set = "behavioural"
    models = ["numpy_logreg", "logreg", "random_forest", "xgboost", "mlp"]
    seeds = [42]
    target_fprs = [0.01, 0.001]

An optional ``defence`` key selects a training-time defence from
``docs/DEFENCES.md`` (default ``"none"``), or one of its two controls
(``"duplication"``, ``"jitter"``, decision 0012); feature hardening is the
``invariant`` feature set rather than a defence key. An optional ``attempted``
key says how flows labelled Attempted are treated: ``"benign"`` (default,
decision 0004) or ``"excluded"`` from every partition (decision 0012). An
optional ``dataset`` key selects the data (default ``"cicids2017_improved"``;
``"unsw_nb15"`` for Milestone 8), and the feature set must belong to it.

Each seed selects both the split manifests built with that seed and the model's
own randomness, so spread across seeds reflects both sources of variation.
"""

from __future__ import annotations

import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

from robustnids.data.cicids2017 import DATASET_NAME as CICIDS2017
from robustnids.features.preprocess import DATASET_FEATURE_SETS, FEATURE_SETS
from robustnids.models.registry import MODELS

DEFENCES: tuple[str, ...] = (
    "none",
    "augmentation",
    "adversarial_training",
    "duplication",
    "jitter",
)
ATTEMPTED_TREATMENTS: tuple[str, ...] = ("benign", "excluded")


class ConfigError(ValueError):
    """Raised for an invalid experiment configuration."""


@dataclass(frozen=True)
class ExperimentConfig:
    id: str
    title: str
    research_question: str
    splits: tuple[str, ...]
    feature_set: str
    models: tuple[str, ...]
    seeds: tuple[int, ...]
    target_fprs: tuple[float, ...]
    defence: str = "none"
    dataset: str = CICIDS2017
    attempted: str = "benign"

    def __post_init__(self) -> None:
        unknown_models = sorted(set(self.models) - set(MODELS))
        if unknown_models:
            raise ConfigError(f"Unknown models: {unknown_models}")
        if self.feature_set not in FEATURE_SETS:
            raise ConfigError(f"Unknown feature set {self.feature_set!r}")
        if self.dataset not in DATASET_FEATURE_SETS:
            raise ConfigError(
                f"Unknown dataset {self.dataset!r}; "
                f"choose from {sorted(DATASET_FEATURE_SETS)}"
            )
        if self.feature_set not in DATASET_FEATURE_SETS[self.dataset]:
            raise ConfigError(
                f"Feature set {self.feature_set!r} does not belong to {self.dataset}; "
                f"choose from {list(DATASET_FEATURE_SETS[self.dataset])}"
            )
        if self.defence != "none" and self.dataset != CICIDS2017:
            raise ConfigError("The defences are defined for CIC-IDS2017 only")
        if not self.splits or not self.models or not self.seeds or not self.target_fprs:
            raise ConfigError("splits, models, seeds and target_fprs must not be empty")
        if not all(0 < fpr < 1 for fpr in self.target_fprs):
            raise ConfigError("Every target false-positive rate must be in (0, 1)")
        if self.defence not in DEFENCES:
            raise ConfigError(
                f"Unknown defence {self.defence!r}; choose from {list(DEFENCES)}"
            )
        if self.attempted not in ATTEMPTED_TREATMENTS:
            raise ConfigError(
                f"Unknown Attempted treatment {self.attempted!r}; "
                f"choose from {list(ATTEMPTED_TREATMENTS)}"
            )
        if self.attempted != "benign" and self.dataset != CICIDS2017:
            raise ConfigError("Only CIC-IDS2017 has Attempted flows")


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    allowed = {field.name for field in fields(ExperimentConfig)}
    required = {
        field.name for field in fields(ExperimentConfig) if field.default is MISSING
    }
    missing, unknown = required - raw.keys(), raw.keys() - allowed
    if missing or unknown:
        raise ConfigError(
            f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    return ExperimentConfig(
        id=str(raw["id"]),
        title=str(raw["title"]),
        research_question=str(raw["research_question"]),
        splits=tuple(str(name) for name in raw["splits"]),
        feature_set=str(raw["feature_set"]),
        models=tuple(raw["models"]),
        seeds=tuple(int(seed) for seed in raw["seeds"]),
        target_fprs=tuple(float(fpr) for fpr in raw["target_fprs"]),
        defence=str(raw.get("defence", "none")),
        dataset=str(raw.get("dataset", CICIDS2017)),
        attempted=str(raw.get("attempted", "benign")),
    )
