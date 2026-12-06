"""Run an experiment and write one run record per model and seed.

A run record holds everything needed to trace a reported number back to how
it was produced: the configuration, the git commit (and whether the working
tree had uncommitted changes), the source data hash, the split parameters,
library versions, timings and every metric.

Order of operations in each run, which is what keeps the test set honest:

1. Fit preprocessing and the classifier on the training partition only.
2. Score the validation partition and choose alert thresholds from its benign
   flows at each target false-positive rate.
3. Score the test partition once and apply the frozen thresholds.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data.audit import markdown_table
from robustnids.evaluation import metrics
from robustnids.experiments.config import ExperimentConfig
from robustnids.features.preprocess import feature_columns
from robustnids.models.registry import CLASSIFIER_STEP, build_model, fit_model
from robustnids.splits import TEST, TRAIN, VALIDATION, LoadedSplit

logger = logging.getLogger(__name__)

_LIBRARIES = ("numpy", "pandas", "scikit-learn", "xgboost-cpu", "torch")


def git_state() -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {name: version(name) for name in _LIBRARIES},
        "git": git_state(),
    }


def _json_safe(value: object) -> object:
    """Replace NaN with None so run records are standard JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def training_diagnostics(classifier: object) -> dict[str, float]:
    """Convergence information exposed by the fitted classifier, if any.

    Lets a reader check whether an iterative model stopped because it
    converged or because it ran out of iterations.
    """
    diagnostics: dict[str, float] = {}
    for attribute in ("n_epochs_", "n_iter_", "best_holdout_loss_", "gradient_norm_"):
        value = getattr(classifier, attribute, None)
        if value is not None:
            diagnostics[attribute.rstrip("_")] = float(np.max(value))
    for attribute in ("loss_history_", "holdout_loss_history_"):
        history = getattr(classifier, attribute, None)
        if history:
            diagnostics[f"final_{attribute.removesuffix('_history_')}"] = float(
                history[-1]
            )
    if hasattr(classifier, "max_iter"):
        diagnostics["max_iter"] = float(classifier.max_iter)
    if hasattr(classifier, "max_epochs"):
        diagnostics["max_epochs"] = float(classifier.max_epochs)
    return diagnostics


def run_one(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    frame: pd.DataFrame,
    split: LoadedSplit,
) -> dict[str, object]:
    features = frame[list(feature_columns(config.feature_set))]
    is_attack = frame["is_attack"].to_numpy()
    train, validation, test = (split.partition == p for p in (TRAIN, VALIDATION, TEST))

    model = build_model(model_name, config.feature_set, seed)
    started = time.perf_counter()
    fit_model(model, features[train], is_attack[train])
    fit_seconds = time.perf_counter() - started

    validation_scores = model.predict_proba(features[validation])[:, 1]
    thresholds = metrics.operating_points(
        validation_scores, is_attack[validation], config.target_fprs
    )

    started = time.perf_counter()
    test_scores = model.predict_proba(features[test])[:, 1]
    predict_seconds = time.perf_counter() - started

    return {
        "experiment": config.id,
        "model": model_name,
        "seed": seed,
        "split": split.name,
        "split_params": split.metadata["params"],
        "feature_set": config.feature_set,
        "partition_sizes": {
            "train": int(train.sum()),
            "validation": int(validation.sum()),
            "test": int(test.sum()),
        },
        "thresholds": {f"fpr_{fpr:g}": value for fpr, value in thresholds.items()},
        "training": training_diagnostics(model.named_steps[CLASSIFIER_STEP]),
        "timing": {
            "fit_seconds": fit_seconds,
            "predict_ms_per_10k_flows": predict_seconds / test.sum() * 1e7,
        },
        "validation": metrics.ranking_metrics(is_attack[validation], validation_scores),
        "test": metrics.evaluate(
            is_attack[test],
            test_scores,
            frame["family"].to_numpy()[test],
            thresholds,
            split.seen_in_train[test],
        ),
    }


def run_experiment(
    config: ExperimentConfig,
    frame: pd.DataFrame,
    split: LoadedSplit,
    source_sha256: str,
    out_dir: Path,
) -> list[dict[str, object]]:
    env = environment()
    if env["git"]["dirty"]:
        logger.warning(
            "The working tree has uncommitted changes; results will be marked as "
            "not reproducible from a commit"
        )
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for model_name in config.models:
        for seed in config.seeds:
            logger.info("Running %s (seed %d)", model_name, seed)
            record = run_one(config, model_name, seed, frame, split)
            record["source_sha256"] = source_sha256
            record["environment"] = env
            record = _json_safe(record)
            (runs_dir / f"{model_name}_seed{seed}.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            records.append(record)
            logger.info(
                "Finished %s in %.0f s", model_name, record["timing"]["fit_seconds"]
            )
    (out_dir / "summary.md").write_text(
        render_summary(config, records), encoding="utf-8", newline="\n"
    )
    return records


def _value(value: object) -> float:
    return float("nan") if value is None else float(value)


def render_summary(config: ExperimentConfig, records: list[dict]) -> str:
    primary = f"fpr_{config.target_fprs[0]:g}"
    rows, family_rows = {}, {}
    for record in records:
        key = f"{record['model']} (seed {record['seed']})"
        test_all = record["test"]["all"]
        point = test_all["operating_points"][primary]
        unseen = record["test"].get("unseen_vectors", {})
        rows[key] = {
            "pr_auc": _value(test_all["ranking"]["pr_auc"]),
            "roc_auc": _value(test_all["ranking"]["roc_auc"]),
            f"recall@{primary}": _value(point["recall"]),
            f"fp_per_10k@{primary}": _value(point["false_positives_per_10k_benign"]),
            f"unseen_recall@{primary}": _value(
                unseen.get("operating_points", {}).get(primary, {}).get("recall")
            ),
            "fit_seconds": _value(record["timing"]["fit_seconds"]),
            "ms_per_10k": _value(record["timing"]["predict_ms_per_10k_flows"]),
        }
        family_rows[key] = {
            f"{family} (n={stats['flows']:,})": _value(stats["recall"])
            for family, stats in point["families"].items()
        }
    git = records[0]["environment"]["git"] if records else {}
    lines = [
        f"# {config.id}: {config.title}",
        "",
        "Generated by `robustnids experiment run`. Do not edit by hand.",
        "",
        f"- Research question: {config.research_question}",
        f"- Split: `{config.split}`; feature set: `{config.feature_set}`",
        f"- Thresholds chosen on validation benign flows at FPR "
        f"{', '.join(f'{f:g}' for f in config.target_fprs)}; primary: {primary}",
        f"- Commit: `{git.get('commit')}`"
        + (" (**uncommitted changes present**)" if git.get("dirty") else ""),
        f"- Source SHA-256: `{records[0]['source_sha256'] if records else ''}`",
        "",
        "## Detection on the test partition",
        "",
        "`unseen_recall` counts only test flows whose exact feature vector never "
        "occurs in training.",
        "",
        markdown_table(pd.DataFrame.from_dict(rows, orient="index")),
        "",
        f"## Recall per attack family at {primary}",
        "",
        "`n` is the number of test flows of each family. Families with very few "
        "flows give unreliable recall and are not interpreted on their own.",
        "",
        markdown_table(pd.DataFrame.from_dict(family_rows, orient="index")),
    ]
    return "\n".join(lines) + "\n"
