import copy
import json
from pathlib import Path

import pytest

from conftest import read_json
from robustnids import cli
from robustnids.experiments import reproduce

ROOT = Path(__file__).resolve().parents[1]
RECORD = "E04/runs/time_block/xgboost_seed42.json"


@pytest.fixture
def record() -> dict:
    """A real committed record, attacked, so every section is present."""
    return read_json(ROOT / "reports" / "experiments" / RECORD)


def _write(directory: Path, record: dict, relative: str = RECORD) -> None:
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_an_identical_record_reproduces(record) -> None:
    assert reproduce.differences(record, copy.deepcopy(record)) == []


def test_timings_and_environment_are_not_compared(record) -> None:
    rerun = copy.deepcopy(record)
    rerun["timing"]["fit_seconds"] += 100
    rerun["environment"]["git"]["commit"] = "f" * 40
    rerun["attack"]["attack_seconds"] += 5
    assert reproduce.differences(record, rerun) == []


def test_a_changed_count_is_named(record) -> None:
    rerun = copy.deepcopy(record)
    point = rerun["test"]["all"]["operating_points"]["fpr_0.01"]
    committed = point["false_positives"]
    point["false_positives"] += 1
    assert reproduce.differences(record, rerun) == [
        "test/all/operating_points/fpr_0.01/false_positives: rerun "
        f"{committed + 1}, committed {committed}"
    ]


def test_a_changed_attack_grid_cell_is_named(record) -> None:
    rerun = copy.deepcopy(record)
    rerun["attack"]["fpr_0.01"]["all"]["robust_recall"][7][8] += 0.001
    found = reproduce.differences(record, rerun)
    assert found and found[0].startswith("attack/fpr_0.01/all/robust_recall/7/8:")


@pytest.mark.parametrize(
    ("path", "change", "reproduced"),
    [
        (("thresholds", "fpr_0.01"), 1e-15, True),
        (("thresholds", "fpr_0.01"), 1e-9, False),
        (("test", "all", "ranking", "roc_auc"), 1e-8, True),
        (("test", "all", "ranking", "roc_auc"), 1e-4, False),
        (("test", "all", "operating_points", "fpr_0.01", "recall"), 1e-15, False),
    ],
)
def test_tolerances_follow_the_plan(record, path, change, reproduced) -> None:
    rerun = copy.deepcopy(record)
    target = rerun
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = target[path[-1]] * (1 + change) + change
    assert (reproduce.differences(record, rerun) == []) is reproduced


def test_structural_changes_are_reported(record) -> None:
    rerun = copy.deepcopy(record)
    del rerun["partition_sizes"]["validation"]
    rerun["split_params"]["extra"] = 1
    rerun["attack"]["grid"]["paddings"].append(2048)
    found = reproduce.differences(record, rerun)
    assert "partition_sizes/validation: missing from the rerun" in found
    assert "split_params/extra: not in the committed record" in found
    assert any(f.startswith("attack/grid/paddings: 10 items") for f in found)


def test_compare_command_writes_the_report(record, tmp_path: Path) -> None:
    reference, rerun = tmp_path / "reference", tmp_path / "rerun"
    _write(reference, record)
    _write(rerun, record)
    output = tmp_path / "report.md"
    arguments = ["experiment", "compare", str(rerun), "--reference-dir", str(reference)]

    assert cli.main([*arguments, "--output", str(output)]) == cli.EXIT_OK
    report = output.read_text(encoding="utf-8")
    assert "**1 of 1 rerun records reproduce the committed ones.**" in report
    assert "| E04 | 1 | 1 | 42 |" in report

    changed = copy.deepcopy(record)
    changed["partition_sizes"]["test"] += 1
    _write(rerun, changed)
    _write(rerun, record, "E04/runs/time_block/logreg_seed42.json")
    assert cli.main([*arguments, "--output", str(output)]) == (
        cli.EXIT_VERIFICATION_FAILED
    )
    report = output.read_text(encoding="utf-8")
    assert "**0 of 2 rerun records reproduce" in report
    assert "partition_sizes/test: rerun" in report
    assert "no committed record at this path" in report


def test_compare_needs_rerun_records(tmp_path: Path) -> None:
    status = cli.main(["experiment", "compare", str(tmp_path)])
    assert status == cli.EXIT_ERROR


def test_seeds_option_runs_only_those_seeds(monkeypatch, tmp_path: Path) -> None:
    captured = {}
    monkeypatch.setattr(cli, "_load_labelled", lambda *args: (None, "0" * 64))
    monkeypatch.setattr(
        cli.runner,
        "run_experiment",
        lambda config, *args, **kwargs: captured.update(seeds=config.seeds),
    )
    config = ROOT / "configs" / "experiments" / "E02_split_sensitivity.toml"
    base = ["experiment", "run", str(config), "--out-dir", str(tmp_path)]

    assert cli.main([*base, "--seeds", "42"]) == cli.EXIT_OK
    assert captured["seeds"] == (42,)
    assert cli.main([*base, "--seeds", "7"]) == cli.EXIT_ERROR


def _older(record: dict) -> dict:
    """The record as Milestones 4 to 6 wrote it, before calibration and defences."""
    older = copy.deepcopy(record)
    older.pop("calibration", None)
    older.pop("defence", None)
    older["partition_sizes"].pop("extra_training", None)
    return older


def _newer(record: dict) -> dict:
    """The record as the pipeline writes it now, with no defence."""
    newer = copy.deepcopy(record)
    newer["calibration"] = {"method": "isotonic", "test_brier_raw": 0.01}
    newer["defence"] = {"name": "none"}
    newer["partition_sizes"]["extra_training"] = 0
    return newer


def test_fields_an_older_record_predates_are_accepted_and_listed(record) -> None:
    rerun = _newer(record)
    rerun["defence"] = {"name": "none"}
    rerun["partition_sizes"]["extra_training"] = 0
    added: list[str] = []
    assert reproduce.differences(_older(record), rerun, added=added) == []
    assert sorted(added) == [
        "calibration",
        "defence",
        "partition_sizes/extra_training",
    ]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r.update(defence={"name": "augmentation", "added": 10}), "defence"),
        (lambda r: r["partition_sizes"].update(extra_training=5), "extra_training"),
        (lambda r: r.update(unexpected=1), "unexpected"),
    ],
)
def test_newer_fields_that_change_the_run_are_differences(
    record, change, field
) -> None:
    rerun = copy.deepcopy(record)
    rerun["defence"] = {"name": "none"}
    rerun["partition_sizes"]["extra_training"] = 0
    change(rerun)
    found = reproduce.differences(_older(record), rerun, added=[])
    assert any(field in difference for difference in found)


def test_records_stored_directly_under_runs_are_paired(record, tmp_path: Path) -> None:
    reference, rerun = tmp_path / "reference", tmp_path / "rerun"
    _write(reference, _older(record), "E04/runs/xgboost_seed42.json")
    _write(rerun, _newer(record))

    [comparison] = reproduce.compare_dirs(reference, rerun)
    assert comparison.reproduced
    report = reproduce.render_report([comparison])
    assert "## Fields the committed records predate" in report
    assert "| E04 | `calibration`, `defence`, `partition_sizes/extra_training` |" in (
        report
    )


def _without_milestone5_fields(record: dict) -> dict:
    """The record as Milestone 4 wrote it: no recall intervals, no per-day split."""
    older = _older(record)
    older["test"].pop("by_day", None)
    for section in older["test"].values():
        for point in section["operating_points"].values():
            for family in point["families"].values():
                family.pop("recall_low", None)
                family.pop("recall_high", None)
    return older


def test_milestone4_records_are_compared_on_their_fields(record, tmp_path) -> None:
    assert "by_day" in record["test"]
    added: list[str] = []
    older = _without_milestone5_fields(record)
    assert reproduce.differences(older, _newer(record), added=added) == []
    assert "test/by_day" in added
    assert "test/all/operating_points/fpr_0.01/families/dos/recall_low" in added

    _write(tmp_path / "reference", older)
    _write(tmp_path / "rerun", _newer(record))
    report = reproduce.render_report(
        reproduce.compare_dirs(tmp_path / "reference", tmp_path / "rerun")
    )
    assert "`test/*/operating_points/*/families/*/recall_low`" in report
    assert "`test/by_day`" in report


def test_an_impossible_interval_is_a_difference(record) -> None:
    rerun = _newer(record)
    rerun["test"]["all"]["operating_points"]["fpr_0.01"]["families"]["dos"][
        "recall_low"
    ] = 2.0
    found = reproduce.differences(_without_milestone5_fields(record), rerun, added=[])
    assert found == [
        "test/all/operating_points/fpr_0.01/families/dos/recall_low: "
        "not in the committed record"
    ]


@pytest.mark.parametrize("bound", [1.0000000000000002, -2.7755575615628914e-17])
def test_interval_bounds_may_round_past_zero_and_one(record, bound) -> None:
    rerun = _newer(record)
    rerun["test"]["all"]["operating_points"]["fpr_0.01"]["families"]["dos"][
        "recall_high"
    ] = bound
    older = _without_milestone5_fields(record)
    assert reproduce.differences(older, rerun, added=[]) == []
