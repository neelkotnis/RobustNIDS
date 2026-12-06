import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_capture
from robustnids import splits
from robustnids.data import cicids2017 as schema
from robustnids.data.audit import row_hashes
from robustnids.experiments import config as experiment_config
from robustnids.experiments import runner

ROOT = Path(__file__).resolve().parents[1]
E01 = ROOT / "configs" / "experiments" / "E01_time_block_baselines.toml"


def test_committed_experiment_configs_are_valid() -> None:
    configs = sorted((ROOT / "configs" / "experiments").glob("*.toml"))

    assert E01 in configs
    for path in configs:
        experiment_config.load_config(path)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_with_missing_or_unknown_keys_is_rejected(tmp_path: Path) -> None:
    text = E01.read_text(encoding="utf-8").replace('feature_set = "behavioural"', "")
    path = _write(tmp_path, text + 'colour = "blue"\n')

    with pytest.raises(experiment_config.ConfigError, match="feature_set.*colour"):
        experiment_config.load_config(path)


def test_config_with_unknown_model_is_rejected(tmp_path: Path) -> None:
    text = E01.read_text(encoding="utf-8").replace('"logreg",', '"svm",')

    with pytest.raises(experiment_config.ConfigError, match="svm"):
        experiment_config.load_config(_write(tmp_path, text))


def _small_config() -> experiment_config.ExperimentConfig:
    return experiment_config.ExperimentConfig(
        id="T01",
        title="test",
        research_question="RQ1",
        split="time_block",
        feature_set="behavioural",
        models=("numpy_logreg", "xgboost"),
        seeds=(1,),
        target_fprs=(0.05, 0.01),
    )


@pytest.fixture(scope="module")
def capture_and_split(tmp_path_factory):
    flows = make_capture()
    split = splits.time_block_split(flows, seed=0)
    hashes = row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    directory = tmp_path_factory.mktemp("splits")
    seen = splits.seen_in_train(split.partition, hashes)
    splits.save(split, flows, seen, directory, source_sha256="abc")
    return flows, splits.load(directory, "time_block", flows, source_sha256="abc")


def test_experiment_writes_a_record_per_model_and_a_summary(
    capture_and_split, tmp_path: Path
) -> None:
    flows, split = capture_and_split

    runner.run_experiment(_small_config(), flows, split, "abc", tmp_path)

    record = json.loads((tmp_path / "runs" / "xgboost_seed1.json").read_text())
    assert record["source_sha256"] == "abc"
    assert record["split_params"]["block_minutes"] == splits.DEFAULT_BLOCK_MINUTES
    assert {"commit", "dirty"} <= record["environment"]["git"].keys()
    assert set(record["test"]) == {"all", "unseen_vectors"}
    assert (
        record["test"]["all"]["ranking"]["flows"] == record["partition_sizes"]["test"]
    )
    numpy_record = json.loads(
        (tmp_path / "runs" / "numpy_logreg_seed1.json").read_text()
    )
    expected = {"n_iter", "max_iter", "final_loss", "gradient_norm"}
    assert expected <= numpy_record["training"].keys()
    summary = (tmp_path / "summary.md").read_text()
    assert "(n=" in summary
    assert "numpy_logreg (seed 1)" in summary
    assert "xgboost (seed 1)" in summary


def test_thresholds_do_not_depend_on_test_data(capture_and_split) -> None:
    flows, split = capture_and_split
    config = _small_config()
    altered = flows.copy()
    test_rows = split.partition == splits.TEST
    altered.loc[test_rows, "flow_duration"] *= 1000  # change only the test flows

    original = runner.run_one(config, "numpy_logreg", 1, flows, split)
    changed = runner.run_one(config, "numpy_logreg", 1, altered, split)

    assert original["thresholds"] == changed["thresholds"]
    assert original["validation"] == changed["validation"]
    assert original["test"] != changed["test"]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_training_diagnostics_reveal_whether_a_model_converged() -> None:
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    stopped_early = LogisticRegression(max_iter=2).fit(X, y)

    diagnostics = runner.training_diagnostics(stopped_early)

    assert diagnostics["n_iter"] == diagnostics["max_iter"] == 2
