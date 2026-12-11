"""UNSW-NB15 from processed records to experiments (decision 0009)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import read_json, unsw_capture, write_unsw_raw
from robustnids import splits
from robustnids.cli import main
from robustnids.data import unsw_nb15 as schema
from robustnids.experiments import config as experiment_config
from robustnids.experiments import runner
from robustnids.features.preprocess import feature_columns
from robustnids.models.registry import build_model, fit_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def processed(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("unsw")
    manifest = write_unsw_raw(root / "raw", unsw_capture())
    schema.ingest(root / "raw", manifest, root / "processed")
    return root


@pytest.fixture(scope="module")
def frame(processed: Path) -> pd.DataFrame:
    return schema.add_targets(schema.load_processed(processed / "processed"))


def test_families_merge_spellings_and_runs_become_days(frame: pd.DataFrame) -> None:
    families = set(frame["family"].astype(str))
    assert families == {*schema.FAMILY_BY_CATEGORY.values(), "benign"}
    # " Fuzzers ", "Backdoor" and " Shellcode" in the raw files.
    assert {"fuzzers", "backdoors", "shellcode"} <= families
    assert (frame["is_attack"] == (frame["family"] != "benign")).all()
    assert list(frame["day"].cat.categories) == ["run1", "run2"]
    assert frame["id"].is_unique
    assert frame.loc[0, "timestamp"] == pd.Timestamp("2015-01-22 11:50:15")


def test_unknown_categories_and_disagreeing_labels_are_rejected() -> None:
    with pytest.raises(schema.SchemaError, match="outside the taxonomy"):
        schema.family_of(pd.Series(["Generic", "Ransomware"]))

    frame = pd.DataFrame(
        {"attack_cat": ["", "Generic"], "label": [1, 1], "stime": [0, 10]}
    )
    with pytest.raises(schema.SchemaError, match="1 records have a label"):
        schema.add_targets(frame)


def test_feature_sets_follow_decision_0009() -> None:
    behavioural = set(feature_columns("unsw_behavioural"))
    no_ttl = set(feature_columns("unsw_behavioural_no_ttl"))
    assert len(behavioural) == 36 and len(no_ttl) == 33
    assert behavioural - no_ttl == set(schema.TTL_COLUMNS)
    excluded = {
        *schema.IDENTIFIER_COLUMNS,
        *schema.TIME_COLUMNS,
        *schema.LABEL_COLUMNS,
        *schema.CONNECTION_IDENTIFIER_COLUMNS,
        *schema.RUN_REVEALING_COLUMNS,
    }
    assert not behavioural & excluded


def test_every_unsw_regime_is_built(frame: pd.DataFrame) -> None:
    built, hashes = splits.build_all_unsw(frame, seed=1)
    by_name = {split.name: split.partition for split in built}
    assert list(by_name) == [
        "random",
        "duplicate_grouped",
        "time_block",
        "period_forward",
        *(f"loo_{family}" for family in schema.HELD_OUT_FAMILIES),
    ]
    assert len(hashes) == len(frame)

    forward = by_name["period_forward"]
    run2 = (frame["day"] == "run2").to_numpy()
    assert (forward[run2] == splits.TEST).all()
    assert set(forward[~run2]) == {splits.TRAIN, splits.VALIDATION}

    loo = by_name["loo_dos"]
    dos = (frame["family"] == "dos").to_numpy()
    assert (loo[dos] == splits.TEST).all()
    others = frame["is_attack"].to_numpy() & ~dos
    assert not (loo[others] == splits.TEST).any()
    # Worms is too small to hold out and stays in training only.
    assert "loo_worms" not in by_name


def test_models_handle_the_text_categories(frame: pd.DataFrame) -> None:
    columns = list(feature_columns("unsw_behavioural"))
    for name in ("logreg", "random_forest"):
        model = build_model(name, "unsw_behavioural", seed=1)
        fit_model(model, frame[columns], frame["is_attack"].to_numpy())
        unseen = frame[columns].head(3).assign(proto="sctp", service="smtp")
        assert model.predict_proba(unseen).shape == (3, 2)


def test_configs_check_the_dataset_and_feature_set() -> None:
    settings = {
        "id": "T",
        "title": "t",
        "research_question": "RQ1",
        "splits": ("time_block",),
        "models": ("logreg",),
        "seeds": (1,),
        "target_fprs": (0.01,),
    }
    config = experiment_config.ExperimentConfig(
        **settings, feature_set="unsw_behavioural", dataset="unsw_nb15"
    )
    assert config.dataset == "unsw_nb15"
    with pytest.raises(experiment_config.ConfigError, match="does not belong"):
        experiment_config.ExperimentConfig(
            **settings, feature_set="behavioural", dataset="unsw_nb15"
        )
    with pytest.raises(experiment_config.ConfigError, match="CIC-IDS2017 only"):
        experiment_config.ExperimentConfig(
            **settings,
            feature_set="unsw_behavioural",
            dataset="unsw_nb15",
            defence="augmentation",
        )


def test_e07_and_e08_configurations() -> None:
    root = ROOT / "configs" / "experiments"
    configs = {
        path.name[:4]: experiment_config.load_config(path)
        for path in sorted(root.glob("E0[78]?_*.toml"))
    }
    assert sorted(configs) == ["E07a", "E07b", "E08a", "E08b"]
    for key, config in configs.items():
        assert config.dataset == "unsw_nb15"
        expected = (
            "unsw_behavioural" if key.endswith("a") else "unsw_behavioural_no_ttl"
        )
        assert config.feature_set == expected
        assert config.seeds == (42, 43, 44)
        assert config.target_fprs == (0.01, 0.001)
    assert configs["E07a"].splits == ("random", "duplicate_grouped", "time_block")
    assert configs["E08a"].splits == (
        *(f"loo_{family}" for family in schema.HELD_OUT_FAMILIES),
        "period_forward",
    )
    assert configs["E07a"].splits == configs["E07b"].splits
    assert configs["E08a"].splits == configs["E08b"].splits


def test_splits_and_an_experiment_run_from_the_cli(
    processed: Path, tmp_path: Path, monkeypatch
) -> None:
    common = ["--dataset", "unsw_nb15", "--processed-dir", str(processed / "processed")]
    assert (
        main(
            [
                "splits",
                "make",
                *common,
                "--out-dir",
                str(tmp_path / "splits"),
                "--report-dir",
                str(tmp_path / "split_reports"),
                "--seeds",
                "1",
            ]
        )
        == 0
    )
    summary = (tmp_path / "split_reports" / "seed1.md").read_text(encoding="utf-8")
    assert "January run" in summary  # the period-forward description

    config = tmp_path / "T07.toml"
    config.write_text(
        'id = "T07"\ntitle = "t"\nresearch_question = "RQ2"\n'
        'splits = ["period_forward", "loo_generic"]\n'
        'feature_set = "unsw_behavioural_no_ttl"\nmodels = ["logreg"]\n'
        'seeds = [1]\ntarget_fprs = [0.05]\ndataset = "unsw_nb15"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runner, "git_state", lambda outputs=None: {"commit": "abc", "dirty": False}
    )
    arguments = [
        str(config),
        "--processed-dir",
        str(processed / "processed"),
        "--splits-dir",
        str(tmp_path / "splits"),
        "--out-dir",
        str(tmp_path / "experiments"),
    ]
    assert main(["experiment", "run", *arguments]) == 0
    record = read_json(
        tmp_path
        / "experiments"
        / "T07"
        / "runs"
        / "period_forward"
        / "logreg_seed1.json"
    )
    assert record["feature_set"] == "unsw_behavioural_no_ttl"
    assert record["partition_sizes"]["test"] == int(
        np.sum(schema.load_processed(processed / "processed")["stime"] >= 1_424_000_000)
    )
    # The evasion attack is not defined for this dataset (decision 0009).
    assert main(["adversarial", "attack", *arguments]) != 0
