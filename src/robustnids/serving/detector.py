"""A built detector: the model file, its model card, and scoring with frozen thresholds.

A model directory holds two files:

- ``model.joblib``: the fitted pipeline (preprocessing and classifier);
- ``model_card.json``: how the model was built, its features and thresholds,
  its measured performance, its limitations, and the model file's SHA-256.

Loading a joblib file can run arbitrary code, so :func:`load` hashes the file
and refuses it unless the hash matches the card beside it. That protects
against a corrupted or swapped file, not against a forged card: model files
must only come from ``robustnids model build`` or the project's own release.

Scores are deterministic. A random forest normally adds its trees'
probabilities in whatever order its threads finish, which can change a score
in the last bit from one call to the next; the loaded forest therefore scores
on one thread. A score within ``TIE_TOLERANCE`` of a threshold counts as equal
to it, so such rounding cannot flip a flag.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from robustnids.provenance import sha256_file

CARD_VERSION = 1
MODEL_FILENAME = "model.joblib"
CARD_FILENAME = "model_card.json"
TIE_TOLERANCE = 1e-9

# Flag name -> what it means; each has a frozen threshold in the model card.
FLAGS: dict[str, str] = {
    "alert": "score above the threshold set at the alert false-positive rate",
    "strict_alert": "score above the threshold set at the strict false-positive rate",
    "review": "score above the review threshold (D4): worth an analyst's look",
}


class ModelFileError(ValueError):
    """Raised when a model directory is incomplete, altered or incompatible."""


def _installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


@dataclass(frozen=True)
class Detector:
    """A fitted pipeline with the thresholds and features its card records."""

    model: object
    card: dict

    @property
    def features(self) -> list[str]:
        return list(self.card["features"])

    @property
    def thresholds(self) -> dict[str, float]:
        return {
            flag: float(self.card["thresholds"][flag]["threshold"]) for flag in FLAGS
        }

    def score(self, flows: pd.DataFrame) -> pd.DataFrame:
        """Attack scores and flags for flow records with the model's features.

        Missing values (``NaN``) are allowed and handled as in training, where
        infinite rates were also treated as missing. Extra columns are ignored;
        a missing feature column is an error. A flow is flagged when its score
        is strictly above a threshold, as in the experiments.
        """
        missing = [name for name in self.features if name not in flows.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        features = flows[self.features].astype(float)
        scores = self.model.predict_proba(features)[:, 1]
        result = pd.DataFrame({"score": scores}, index=flows.index)
        for flag, threshold in self.thresholds.items():
            result[flag] = scores > threshold + TIE_TOLERANCE
        return result


def save(model: object, card: dict, directory: Path) -> dict:
    """Write the model file, then the card with the file's hash and size.

    Returns the completed card. The card is written last, so an interrupted
    save leaves a directory that :func:`load` refuses.
    """
    directory.mkdir(parents=True, exist_ok=True)
    card_path = directory / CARD_FILENAME
    card_path.unlink(missing_ok=True)
    model_path = directory / MODEL_FILENAME
    joblib.dump(model, model_path, compress=3)
    card = {
        **card,
        "card_version": CARD_VERSION,
        "file": {
            "name": MODEL_FILENAME,
            "sha256": sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
        },
    }
    card_path.write_text(
        json.dumps(card, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return card


def read_card(directory: Path) -> dict:
    """The model card, after checking that the model file matches it.

    Does not load the model, so it is safe to run on a file from anywhere.
    """
    card_path = directory / CARD_FILENAME
    model_path = directory / MODEL_FILENAME
    for path in (card_path, model_path):
        if not path.is_file():
            raise ModelFileError(f"{path} not found")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card.get("card_version") != CARD_VERSION:
        raise ModelFileError(
            f"Unsupported model card version {card.get('card_version')!r} in "
            f"{card_path}; expected {CARD_VERSION}"
        )
    if sha256_file(model_path) != card["file"]["sha256"]:
        raise ModelFileError(
            f"{model_path} does not match the SHA-256 in {card_path}; the file is "
            "corrupted or was replaced, so it will not be loaded"
        )
    return card


def library_mismatches(card: dict) -> list[str]:
    """Libraries installed at a different version from the one that built the model.

    Pickled models are only guaranteed to load correctly with the versions
    that wrote them.
    """
    return [
        f"{name} {built} (installed: {_installed(name) or 'none'})"
        for name, built in card["built"]["libraries"].items()
        if _installed(name) != built
    ]


def load(directory: Path) -> Detector:
    """Load a model directory after checking its hash and library versions."""
    card = read_card(directory)
    mismatches = library_mismatches(card)
    if mismatches:
        raise ModelFileError(
            "The model was built with different library versions: "
            + "; ".join(mismatches)
            + ". Install the locked versions (uv sync) before loading it"
        )
    model = joblib.load(directory / MODEL_FILENAME)
    classifier = model.steps[-1][1]
    if isinstance(classifier, RandomForestClassifier):
        classifier.n_jobs = 1  # trees summed in a fixed order (module docstring)
    detector = Detector(model=model, card=card)
    # A model that cannot score one all-missing flow is not the one described.
    probe = pd.DataFrame([[np.nan] * len(detector.features)], columns=detector.features)
    detector.score(probe)
    return detector
