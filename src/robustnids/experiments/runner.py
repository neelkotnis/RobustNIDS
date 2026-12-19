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
from collections.abc import Callable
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


def git_state(outputs: Path | None = None) -> dict[str, object]:
    """The current commit, and whether the working tree differs from it.

    Files under ``outputs`` are experiment results, not code, so they do not
    count as uncommitted changes. Without this, the records written by one
    experiment would mark every later experiment as dirty.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        pathspecs = [":/"]  # the whole tree, whatever the current folder
        if outputs is not None:
            top = Path(git("rev-parse", "--show-toplevel")).resolve()
            resolved = outputs.resolve()
            if resolved != top and resolved.is_relative_to(top):
                relative = resolved.relative_to(top).as_posix()
                pathspecs.append(f":(top,exclude){relative}")
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", *pathspecs)),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def environment(outputs: Path | None = None) -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {name: version(name) for name in _LIBRARIES},
        "git": git_state(outputs),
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
    return train_and_evaluate(config, model_name, seed, frame, split)[0]


def train_and_evaluate(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    frame: pd.DataFrame,
    split: LoadedSplit,
    extra_training: pd.DataFrame | None = None,
) -> tuple[dict[str, object], object]:
    """Train, choose thresholds and score the test partition once.

    ``extra_training`` holds additional attack flows (such as perturbed copies
    of training attacks, docs/DEFENCES.md) appended to the training partition
    only. Returns the run record and the fitted model, so that later analyses
    (such as the evasion attacks) can reuse the model and its frozen thresholds.
    """
    columns = list(feature_columns(config.feature_set))
    features = frame[columns]
    is_attack = frame["is_attack"].to_numpy()
    train, validation, test = (split.partition == p for p in (TRAIN, VALIDATION, TEST))
    if config.attempted == "excluded":
        # Decision 0012: Attempted flows leave every partition, so they neither
        # train the model nor set or test the thresholds.
        kept = ~frame["attempted"].to_numpy()
        train, validation, test = train & kept, validation & kept, test & kept

    train_features, train_labels = features[train], is_attack[train]
    if extra_training is not None and len(extra_training):
        train_features = pd.concat(
            [train_features, extra_training[columns]], ignore_index=True
        )
        train_labels = np.concatenate(
            [train_labels, np.ones(len(extra_training), dtype=bool)]
        )

    model = build_model(model_name, config.feature_set, seed)
    started = time.perf_counter()
    fit_model(model, train_features, train_labels)
    fit_seconds = time.perf_counter() - started

    validation_scores = model.predict_proba(features[validation])[:, 1]
    thresholds = metrics.operating_points(
        validation_scores, is_attack[validation], config.target_fprs
    )

    started = time.perf_counter()
    test_scores = model.predict_proba(features[test])[:, 1]
    predict_seconds = time.perf_counter() - started

    record = {
        "experiment": config.id,
        "model": model_name,
        "seed": seed,
        "split": split.name,
        "split_params": split.metadata["params"],
        "feature_set": config.feature_set,
        "attempted": config.attempted,
        "partition_sizes": {
            "train": int(train.sum()),
            "extra_training": 0 if extra_training is None else len(extra_training),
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
        "calibration": metrics.calibration(
            validation_scores, is_attack[validation], test_scores, is_attack[test]
        ),
        "test": metrics.evaluate(
            is_attack[test],
            test_scores,
            frame["family"].to_numpy()[test],
            thresholds,
            split.seen_in_train[test],
            frame["day"].astype(str).to_numpy()[test],
        ),
    }
    return record, model


class ResumeError(RuntimeError):
    """Raised when existing run records come from different code."""


def _existing_record(path: Path, env: dict, resume: bool) -> dict | None:
    """A previous record to reuse when resuming, if it is safe to do so."""
    if not resume or not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    previous, current = record["environment"]["git"], env["git"]
    if previous["commit"] != current["commit"] or previous["dirty"] or current["dirty"]:
        raise ResumeError(
            f"{path} was produced by commit {previous['commit']}, not the current "
            f"clean commit {current['commit']}; delete the experiment's folder and "
            "run it again from the start"
        )
    return record


def run_experiment(
    config: ExperimentConfig,
    frame: pd.DataFrame,
    load_split: Callable[[str, int], LoadedSplit],
    source_sha256: str,
    out_dir: Path,
    resume: bool = False,
    run: Callable[..., dict[str, object]] = run_one,
    render: Callable[[ExperimentConfig, list[dict]], str] | None = None,
) -> list[dict[str, object]]:
    """Run every split, seed and model in the configuration.

    ``load_split(name, seed)`` returns the saved split built with that seed.
    With ``resume``, runs whose record was already written by the same clean
    commit are reused instead of repeated. ``run`` produces one record and
    ``render`` the summary; other analyses, such as the evasion attacks, pass
    their own.
    """
    render = render or render_summary
    # Every experiment writes under the same parent folder, so results already
    # written by other experiments are not mistaken for code changes.
    env = environment(outputs=out_dir.parent)
    if env["git"]["dirty"]:
        logger.warning(
            "The working tree has uncommitted changes; results will be marked as "
            "not reproducible from a commit"
        )
    records = []
    total = len(config.splits) * len(config.seeds) * len(config.models)
    for split_name in config.splits:
        runs_dir = out_dir / "runs" / split_name
        runs_dir.mkdir(parents=True, exist_ok=True)
        for seed in config.seeds:
            split = None
            for model_name in config.models:
                path = runs_dir / f"{model_name}_seed{seed}.json"
                position = f"[{len(records) + 1}/{total}]"
                label = f"{position} {split_name} {model_name} seed {seed}"
                record = _existing_record(path, env, resume)
                if record is not None:
                    logger.info("%s: reusing existing record", label)
                    records.append(record)
                    continue
                split = split or load_split(split_name, seed)
                logger.info("%s: running", label)
                record = run(config, model_name, seed, frame, split)
                record["source_sha256"] = source_sha256
                record["environment"] = env
                record = _json_safe(record)
                path.write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
                )
                records.append(record)
                logger.info(
                    "%s: finished in %.0f s", label, record["timing"]["fit_seconds"]
                )
    (out_dir / "summary.md").write_text(
        render(config, records), encoding="utf-8", newline="\n"
    )
    return records


def mean_std(values: list[float]) -> str:
    present = [v for v in values if v is not None and not math.isnan(v)]
    if not present:
        return "n/a"
    mean = float(np.mean(present))
    if len(present) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {float(np.std(present, ddof=1)):.3f}"


def _point(record: dict, subset: str, primary: str) -> dict:
    return record["test"].get(subset, {}).get("operating_points", {}).get(primary, {})


def _matrix(records: list[dict], splits: tuple, models: tuple, cell) -> pd.DataFrame:
    """Rows: splits; columns: models; each cell aggregates the seeds."""
    table = {}
    for split_name in splits:
        table[split_name] = {
            model: mean_std(
                [
                    cell(r)
                    for r in records
                    if r["split"] == split_name and r["model"] == model
                ]
            )
            for model in models
        }
    frame = pd.DataFrame.from_dict(table, orient="index")
    frame.index.name = "split"
    return frame


def render_summary(config: ExperimentConfig, records: list[dict]) -> str:
    primary = f"fpr_{config.target_fprs[0]:g}"
    commits = sorted({r["environment"]["git"]["commit"] for r in records})
    dirty = any(r["environment"]["git"]["dirty"] for r in records)
    seeds = ", ".join(str(s) for s in config.seeds)

    def matrix(cell) -> str:
        return markdown_table(_matrix(records, config.splits, config.models, cell))

    lines = [
        f"# {config.id}: {config.title}",
        "",
        "Generated by `robustnids experiment run`. Do not edit by hand.",
        "",
        f"- Research question: {config.research_question}",
        f"- Feature set: `{config.feature_set}`; defence: `{config.defence}`; "
        f"seeds: {seeds} (each seed selects both the split and the model's "
        "randomness)",
        f"- Thresholds chosen on validation benign flows at FPR "
        f"{', '.join(f'{f:g}' for f in config.target_fprs)}; primary: {primary}",
        "- Cells show the mean ± standard deviation across seeds.",
        f"- Commit: {', '.join(f'`{c}`' for c in commits)}"
        + (" (**uncommitted changes present**)" if dirty else ""),
        f"- Source SHA-256: `{records[0]['source_sha256'] if records else ''}`",
        "",
        f"## Recall at {primary}",
        "",
        matrix(lambda r: _point(r, "all", primary).get("recall")),
        "",
        f"## Recall at {primary}, test flows with no exact copy in training",
        "",
        matrix(lambda r: _point(r, "unseen_vectors", primary).get("recall")),
        "",
        f"## False positives per 10,000 benign test flows at {primary}",
        "",
        matrix(
            lambda r: _point(r, "all", primary).get("false_positives_per_10k_benign")
        ),
        "",
        "## PR-AUC",
        "",
        "PR-AUC depends on the share of attacks in each test set, so compare it "
        "within a split, not across splits.",
        "",
        matrix(lambda r: r["test"]["all"]["ranking"]["pr_auc"]),
    ]
    for split_name in config.splits:
        lines += _split_details(records, split_name, config.models, primary)
    return "\n".join(lines) + "\n"


def _split_details(records, split_name, models, primary) -> list[str]:
    in_split = [r for r in records if r["split"] == split_name]
    families: dict[str, list[int]] = {}
    for record in in_split:
        for family, stats in _point(record, "all", primary).get("families", {}).items():
            families.setdefault(family, []).append(stats["flows"])
    table = {}
    for model in models:
        runs = [r for r in in_split if r["model"] == model]
        table[model] = {
            f"{family} (n≈{np.mean(counts):,.0f})": mean_std(
                [
                    _point(r, "all", primary)["families"].get(family, {}).get("recall")
                    for r in runs
                ]
            )
            for family, counts in families.items()
        }
    lines = [
        "",
        f"## {split_name}: recall per attack family at {primary}",
        "",
        "Families with very few test flows give unreliable recall; per-run 95% "
        "Wilson intervals are in the run records.",
        "",
        markdown_table(pd.DataFrame.from_dict(table, orient="index")),
    ]
    days = list(in_split[0]["test"].get("by_day", {})) if in_split else []
    if len(days) > 1:
        day_table = {}
        for day in days:
            day_table[day] = {}
            for model in models:
                runs = [r for r in in_split if r["model"] == model]
                points = [
                    r["test"]["by_day"][day]["operating_points"][primary] for r in runs
                ]
                day_table[day][f"{model} FPR"] = mean_std(
                    [p["false_positive_rate"] for p in points]
                )
                day_table[day][f"{model} recall"] = mean_std(
                    [p["recall"] for p in points]
                )
        frame = pd.DataFrame.from_dict(day_table, orient="index")
        frame.index.name = "day"
        lines += [
            "",
            f"### {split_name}: false-positive rate and recall per test day",
            "",
            markdown_table(frame),
        ]
    return lines
