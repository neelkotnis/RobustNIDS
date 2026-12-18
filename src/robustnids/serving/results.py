"""The experiments' run records as tidy tables, for the dashboard.

Everything here is read from ``reports/experiments`` and
``configs/experiments``: no model is trained and nothing is recomputed, so the
dashboard shows exactly the numbers the experiments recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.adversarial import attack, comparison
from robustnids.experiments.config import load_config

ALERT, STRICT = "fpr_0.01", "fpr_0.001"
MODEL_LABELS: dict[str, str] = {
    "numpy_logreg": "Logistic regression (NumPy)",
    **dict(comparison.MODELS),
}
SPLIT_LABELS: dict[str, str] = {
    "random": "Random",
    "duplicate_grouped": "Duplicate-grouped",
    "time_block": "Time-block",
    "day_forward": "Day-forward",
    "period_forward": "Period-forward",
}


def experiments(configs_dir: Path) -> pd.DataFrame:
    """One row per experiment configuration: id, title, dataset, features, defence."""
    rows = []
    for path in sorted(configs_dir.glob("*.toml")):
        config = load_config(path)
        rows.append(
            {
                "experiment": config.id,
                "title": config.title,
                "dataset": config.dataset,
                "feature_set": config.feature_set,
                "defence": config.defence,
            }
        )
    if not rows:
        raise FileNotFoundError(
            f"No experiment configurations in {configs_dir}; run from the "
            "repository's top folder"
        )
    return pd.DataFrame(rows).set_index("experiment")


def _record_paths(reports_dir: Path) -> list[Path]:
    """Run records, whether stored under runs/<split>/ or directly in runs/."""
    return sorted(reports_dir.glob("*/runs/**/*_seed*.json"))


def runs(reports_dir: Path, configs_dir: Path) -> pd.DataFrame:
    """One row per run record, with the headline metrics at both alert thresholds."""
    titles = experiments(configs_dir)
    rows = []
    for path in _record_paths(reports_dir):
        record = json.loads(path.read_text(encoding="utf-8"))
        split = record["split"]
        points = record["test"]["all"]["operating_points"]
        rows.append(
            {
                "experiment": record["experiment"],
                "dataset": titles.loc[record["experiment"], "dataset"],
                "split": split,
                "held_out": split.removeprefix("loo_")
                if split.startswith("loo_")
                else None,
                "model": record["model"],
                "seed": record["seed"],
                "recall": points[ALERT]["recall"],
                "false_positive_rate": points[ALERT]["false_positive_rate"],
                "strict_recall": points[STRICT]["recall"],
                "pr_auc": record["test"]["all"]["ranking"]["pr_auc"],
                "fit_seconds": record["timing"]["fit_seconds"],
                "attacked": "attack" in record,
            }
        )
    return pd.DataFrame(rows)


def by_split(table: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """Mean, lowest and highest over seeds, per split and model (not held-out)."""
    chosen = table[(table["experiment"] == experiment) & table["held_out"].isna()]
    return _over_seeds(chosen, ["split", "model"])


def by_held_out_family(table: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """Recall on each held-out family, per model, over seeds."""
    chosen = table[(table["experiment"] == experiment) & table["held_out"].notna()]
    return _over_seeds(chosen, ["held_out", "model"])


def _over_seeds(chosen: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = chosen.groupby(keys, sort=False)
    summary = grouped.agg(
        recall=("recall", "mean"),
        recall_min=("recall", "min"),
        recall_max=("recall", "max"),
        false_positive_rate=("false_positive_rate", "mean"),
        strict_recall=("strict_recall", "mean"),
        pr_auc=("pr_auc", "mean"),
        seeds=("seed", "nunique"),
    )
    return summary.reset_index()


def robust_recall(
    reports_dir: Path, experiment: str, model: str, threshold: str = ALERT
) -> pd.DataFrame:
    """Recall under attack for every slowdown and padding budget, mean over seeds.

    One row per (dilation, padding) cell of the attack grid; the attacker may use
    any combination up to that budget (docs/THREAT_MODEL.md).
    """
    paths = sorted((reports_dir / experiment).glob(f"runs/**/{model}_seed*.json"))
    grids = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if "attack" in record:
            grids.append(record["attack"][threshold]["all"]["robust_recall"])
    if not grids:
        raise FileNotFoundError(f"No attacked {model} records in {experiment}")
    mean = np.mean(np.asarray(grids, dtype=float), axis=0)
    rows = [
        {
            "dilation": dilation,
            "padding": padding,
            "recall": float(mean[i, j]),
            "seeds": len(grids),
        }
        for i, dilation in enumerate(attack.DILATIONS)
        for j, padding in enumerate(attack.PADDINGS)
    ]
    return pd.DataFrame(rows)


def defences(reports_dir: Path) -> pd.DataFrame:
    """The defence comparison (``adversarial compare-defences``) as a table."""
    table = comparison.summarise(reports_dir)
    rows = [
        {"model": MODEL_LABELS[model], "defence": defence, **values}
        for (defence, model), values in table.items()
    ]
    order = {label: i for i, (_, label) in enumerate(comparison.MODELS)}
    frame = pd.DataFrame(rows)
    return frame.sort_values("model", key=lambda s: s.map(order), kind="stable")
