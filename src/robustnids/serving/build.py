"""Build the served detector from a recorded run, and prove it is that run's model.

A serving configuration (``configs/serving/*.toml``) names one run of an
experiment: its configuration file, model, seed and split, and the target
false-positive rates whose thresholds become the alert, strict alert and review
flags. Example::

    name = "random-forest-augmented"
    description = "Random forest with perturbation augmentation (D2), CIC-IDS2017"
    experiment = "configs/experiments/E05c_perturbation_augmentation.toml"
    model = "random_forest"
    seed = 42
    split = "time_block"
    alert_fpr = 0.01
    strict_alert_fpr = 0.001
    review_fpr = 0.06
    limitations = ["..."]

The build retrains the model exactly as the experiment did, then compares the
result with the experiment's run record: partition sizes, the defence's added
flows, every threshold and every test confusion count must agree. Any
difference stops the build. The saved model is then loaded back and scores the
test partition exactly as the service will (:mod:`robustnids.serving.detector`),
and its alert, strict alert and review counts must match the record too. So a
served model is always the one the reported results describe.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from robustnids.adversarial import defences
from robustnids.experiments import runner
from robustnids.experiments.config import ExperimentConfig, load_config
from robustnids.features.preprocess import feature_columns
from robustnids.serving import detector as detector_file
from robustnids.serving.detector import TIE_TOLERANCE, Detector
from robustnids.splits import TEST, LoadedSplit

_COUNTS = ("true_positives", "false_positives", "false_negatives", "true_negatives")
# Thresholds are averages of leaf values and should be bit-identical; allow
# only rounding-level differences.
_THRESHOLD_TOLERANCE = 1e-12


class ReproductionError(RuntimeError):
    """Raised when a rebuilt model does not reproduce its run record."""


@dataclass(frozen=True)
class ServingConfig:
    name: str
    description: str
    experiment: Path
    model: str
    seed: int
    split: str
    alert_fpr: float
    strict_alert_fpr: float
    review_fpr: float
    limitations: tuple[str, ...]

    @property
    def flag_fprs(self) -> dict[str, float]:
        return {
            "alert": self.alert_fpr,
            "strict_alert": self.strict_alert_fpr,
            "review": self.review_fpr,
        }

    def check_against(self, experiment: ExperimentConfig) -> None:
        """The named run and thresholds must exist in the experiment."""
        problems = []
        if self.model not in experiment.models:
            problems.append(f"model {self.model!r} is not in {experiment.id}")
        if self.seed not in experiment.seeds:
            problems.append(f"seed {self.seed} is not in {experiment.id}")
        if self.split not in experiment.splits:
            problems.append(f"split {self.split!r} is not in {experiment.id}")
        for flag, fpr in self.flag_fprs.items():
            if fpr not in experiment.target_fprs:
                problems.append(
                    f"{flag} false-positive rate {fpr:g} is not one of "
                    f"{experiment.id}'s target rates"
                )
        if problems:
            raise ValueError(
                f"Serving configuration {self.name}: " + "; ".join(problems)
            )


def load_serving_config(path: Path) -> ServingConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    expected = {
        "name",
        "description",
        "experiment",
        "model",
        "seed",
        "split",
        "alert_fpr",
        "strict_alert_fpr",
        "review_fpr",
        "limitations",
    }
    missing, unknown = expected - raw.keys(), raw.keys() - expected
    if missing or unknown:
        raise ValueError(
            f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    return ServingConfig(
        name=str(raw["name"]),
        description=str(raw["description"]),
        experiment=Path(raw["experiment"]),
        model=str(raw["model"]),
        seed=int(raw["seed"]),
        split=str(raw["split"]),
        alert_fpr=float(raw["alert_fpr"]),
        strict_alert_fpr=float(raw["strict_alert_fpr"]),
        review_fpr=float(raw["review_fpr"]),
        limitations=tuple(str(item) for item in raw["limitations"]),
    )


def reference_path(
    reports_dir: Path, experiment_id: str, serving: ServingConfig
) -> Path:
    """Where the experiment wrote the run record for this model, seed and split."""
    return (
        reports_dir
        / experiment_id
        / "runs"
        / serving.split
        / f"{serving.model}_seed{serving.seed}.json"
    )


def differences(record: dict, reference: dict) -> list[str]:
    """Every way a rebuilt run's record differs from the recorded one."""
    found = []

    def compare(what: str, rebuilt: object, recorded: object) -> None:
        if rebuilt != recorded:
            found.append(f"{what}: rebuilt {rebuilt!r}, recorded {recorded!r}")

    compare("source data", record.get("source_sha256"), reference.get("source_sha256"))
    compare("split parameters", record["split_params"], reference["split_params"])
    compare("partition sizes", record["partition_sizes"], reference["partition_sizes"])
    compare(
        "defence",
        record["defence"]["name"],
        reference.get("defence", {}).get("name"),
    )
    compare(
        "added training flows",
        record["defence"].get("added"),
        reference.get("defence", {}).get("added"),
    )
    for key, recorded in reference["thresholds"].items():
        rebuilt = record["thresholds"].get(key)
        if rebuilt is None or not math.isclose(
            rebuilt,
            recorded,
            rel_tol=_THRESHOLD_TOLERANCE,
            abs_tol=_THRESHOLD_TOLERANCE,
        ):
            found.append(f"threshold {key}: rebuilt {rebuilt!r}, recorded {recorded!r}")
    rebuilt_points = record["test"]["all"]["operating_points"]
    for key, point in reference["test"]["all"]["operating_points"].items():
        for count in _COUNTS:
            compare(
                f"test {count} at {key}",
                rebuilt_points.get(key, {}).get(count),
                point[count],
            )
    return found


def _flag_entry(record: dict, fpr: float) -> dict[str, object]:
    key = f"fpr_{fpr:g}"
    point = record["test"]["all"]["operating_points"][key]
    return {
        "target_fpr": fpr,
        "threshold": record["thresholds"][key],
        "test_recall": point["recall"],
        "test_false_positive_rate": point["false_positive_rate"],
        "test_precision": point["precision"],
    }


def model_card(
    serving: ServingConfig,
    experiment: ExperimentConfig,
    record: dict,
    reference: dict,
    reference_file: Path,
    env: dict,
) -> dict:
    """Everything needed to trace the model back to its run (the hash comes later)."""
    return {
        "name": serving.name,
        "description": serving.description,
        "built": {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": env["git"]["commit"],
            "dirty": env["git"]["dirty"],
            "python": env["python"],
            "platform": env["platform"],
            "libraries": env["libraries"],
        },
        "training": {
            "dataset": experiment.dataset,
            "source_sha256": record["source_sha256"],
            "experiment": experiment.id,
            "experiment_config": serving.experiment.as_posix(),
            "model": serving.model,
            "seed": serving.seed,
            "split": serving.split,
            "split_params": record["split_params"],
            "feature_set": experiment.feature_set,
            "defence": record["defence"]["name"],
            "added_training_flows": record["defence"].get("added", 0),
            "partition_sizes": record["partition_sizes"],
            "fit_seconds": record["timing"]["fit_seconds"],
        },
        "features": list(feature_columns(experiment.feature_set)),
        "thresholds": {
            flag: _flag_entry(record, fpr) for flag, fpr in serving.flag_fprs.items()
        },
        "reference": {
            "record": reference_file.as_posix(),
            "commit": reference["environment"]["git"]["commit"],
            "reproduced": True,
        },
        "scoring": {
            "flagged_when": f"score > threshold + {TIE_TOLERANCE:g}",
            "deterministic": True,
        },
        "limitations": list(serving.limitations),
    }


def build(
    serving: ServingConfig,
    experiment: ExperimentConfig,
    frame: pd.DataFrame,
    split: LoadedSplit,
    source_sha256: str,
    reference: dict,
    reference_file: Path,
    env: dict,
) -> tuple[object, dict]:
    """Retrain the named run, check it against its record, and describe it.

    Returns the fitted model and its card (without the file hash, which
    :func:`robustnids.serving.detector.save` adds). Raises
    :class:`ReproductionError` listing every difference from the record.
    """
    serving.check_against(experiment)
    if reference.get("environment", {}).get("git", {}).get("dirty") is not False:
        raise ReproductionError(
            f"{reference_file} was not produced from a clean commit, so it cannot "
            "vouch for the model"
        )
    record, model = defences.train(
        experiment, serving.model, serving.seed, frame, split
    )
    record["source_sha256"] = source_sha256
    # Compare in the form the record was stored in: JSON, with NaN as null.
    record = json.loads(json.dumps(runner._json_safe(record)))
    found = differences(record, reference)
    if found:
        raise ReproductionError(
            f"The rebuilt model does not reproduce {reference_file}:\n- "
            + "\n- ".join(found)
        )
    card = model_card(serving, experiment, record, reference, reference_file, env)
    return model, card


def served_differences(
    detector: Detector,
    serving: ServingConfig,
    frame: pd.DataFrame,
    split: LoadedSplit,
    reference: dict,
) -> list[str]:
    """Where the loaded detector's test flags differ from the recorded counts."""
    test = split.partition == TEST
    flags = detector.score(frame.loc[test])
    is_attack = frame["is_attack"].to_numpy()[test]
    found = []
    for flag, fpr in serving.flag_fprs.items():
        key = f"fpr_{fpr:g}"
        flagged = flags[flag].to_numpy()
        served = {
            "true_positives": int((is_attack & flagged).sum()),
            "false_positives": int((~is_attack & flagged).sum()),
            "false_negatives": int((is_attack & ~flagged).sum()),
            "true_negatives": int((~is_attack & ~flagged).sum()),
        }
        recorded = reference["test"]["all"]["operating_points"][key]
        for count in _COUNTS:
            if served[count] != recorded[count]:
                found.append(
                    f"served {flag} {count}: {served[count]}, "
                    f"recorded at {key}: {recorded[count]}"
                )
    return found


def save_verified(
    model: object,
    card: dict,
    directory: Path,
    serving: ServingConfig,
    frame: pd.DataFrame,
    split: LoadedSplit,
    reference: dict,
) -> dict:
    """Save the model, load it back, and check its test flags against the record.

    Returns the saved card. On any difference the card is deleted, so the
    directory holds nothing :func:`robustnids.serving.detector.load` accepts,
    and :class:`ReproductionError` lists the differences.
    """
    card = detector_file.save(model, card, directory)
    found = served_differences(
        detector_file.load(directory), serving, frame, split, reference
    )
    if found:
        (directory / detector_file.CARD_FILENAME).unlink()
        raise ReproductionError(
            "The saved model does not score the test partition as recorded:\n- "
            + "\n- ".join(found)
        )
    return card


def load_experiment(serving: ServingConfig) -> ExperimentConfig:
    experiment = load_config(serving.experiment)
    serving.check_against(experiment)
    return experiment
