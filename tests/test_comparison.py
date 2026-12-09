import json
from pathlib import Path

import numpy as np
import pytest

from robustnids.adversarial import comparison
from robustnids.cli import main

FPRS = ("fpr_0.01", "fpr_0.001", "fpr_0.06")


def _record(recall: float, attacked: float, fit: float, preparation: float | None):
    grid = np.full((8, 9), recall)
    grid[-1, -1] = attacked
    record = {
        "test": {
            "all": {"operating_points": {fpr: {"recall": recall} for fpr in FPRS}}
        },
        "attack": {fpr: {"all": {"robust_recall": grid.tolist()}} for fpr in FPRS},
        "timing": {"fit_seconds": fit, "predict_ms_per_10k_flows": 30.0},
        "defence": {"name": "none"},
    }
    if preparation is not None:
        record["defence"]["preparation_seconds"] = preparation
    return record


def _write(root: Path, experiment: str, split: str, model: str, seed: int, record):
    path = root / experiment / "runs" / split / f"{model}_seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    """Records for every defence and model: seed 1 and seed 2 differ."""
    for index, (_, time_block, unseen) in enumerate(comparison.DEFENCE_EXPERIMENTS):
        for model, _ in comparison.MODELS:
            for seed, recall in ((1, 0.8), (2, 1.0)):
                attacked = 0.1 * index + 0.2 * seed
                _write(
                    tmp_path,
                    time_block,
                    "time_block",
                    model,
                    seed,
                    _record(recall, attacked, fit=100.0, preparation=10.0 * index),
                )
                for split, value in (("loo_dos", 0.2), ("loo_botnet", 0.6)):
                    _write(
                        tmp_path, unseen, split, model, seed, _record(value, 0, 1, None)
                    )
                _write(
                    tmp_path,
                    unseen,
                    "day_forward",
                    model,
                    seed,
                    _record(0.05, 0, 1, None),
                )
    return tmp_path


def test_summary_averages_seeds_and_held_out_families(reports: Path) -> None:
    table = comparison.summarise(reports)
    row = table["D2 perturbation augmentation", "xgboost"]  # third defence: index 2

    assert row["No attack"] == pytest.approx(0.9)
    assert row["Attacked"] == pytest.approx(np.mean([0.2 + 0.2, 0.2 + 0.4]))
    assert row["Unseen families"] == pytest.approx(0.4)  # mean of 0.2 and 0.6
    assert row["Later days"] == pytest.approx(0.05)
    assert row["Training (s)"] == pytest.approx(120.0)  # fit plus preparation
    assert table["None", "xgboost"]["Training (s)"] == pytest.approx(100.0)


def test_rendered_table_has_one_row_per_model_and_defence(reports: Path) -> None:
    text = comparison.render(comparison.summarise(reports))
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| ") and "---" not in line
    ]

    assert len(rows) == 1 + len(comparison.MODELS) * len(comparison.DEFENCE_EXPERIMENTS)
    assert "| XGBoost | D1 adversarial training | 0.900 |" in text


def test_missing_experiment_is_reported(reports: Path) -> None:
    for path in (reports / "E06d" / "runs" / "day_forward").glob("*.json"):
        path.unlink()
    with pytest.raises(comparison.MissingRecordsError, match="day_forward"):
        comparison.summarise(reports)


def test_cli_writes_the_comparison(reports: Path) -> None:
    output = reports / "defences.md"
    assert (
        main(
            [
                "adversarial",
                "compare-defences",
                "--reports-dir",
                str(reports),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_text(encoding="utf-8").startswith("# Defences compared")
