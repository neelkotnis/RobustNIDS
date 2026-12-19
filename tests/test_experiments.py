import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import make_capture, read_json
from robustnids import splits
from robustnids.data import cicids2017 as schema
from robustnids.data.audit import row_hashes
from robustnids.experiments import config as experiment_config
from robustnids.experiments import runner

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "experiments"
E01 = CONFIGS / "E01_time_block_baselines.toml"


def test_committed_experiment_configs_are_valid() -> None:
    configs = sorted(CONFIGS.glob("*.toml"))

    assert {path.name[:3] for path in configs} >= {"E01", "E02", "E03"}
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


def test_config_defence_is_optional_and_checked(tmp_path: Path) -> None:
    text = E01.read_text(encoding="utf-8")
    assert experiment_config.load_config(_write(tmp_path, text)).defence == "none"

    path = _write(tmp_path, text + 'defence = "augmentation"\n')
    assert experiment_config.load_config(path).defence == "augmentation"

    with pytest.raises(experiment_config.ConfigError, match="Unknown defence"):
        experiment_config.load_config(_write(tmp_path, text + 'defence = "magic"\n'))


def test_config_attempted_treatment_is_optional_and_checked(tmp_path: Path) -> None:
    text = E01.read_text(encoding="utf-8")
    assert experiment_config.load_config(_write(tmp_path, text)).attempted == "benign"

    path = _write(tmp_path, text + 'attempted = "excluded"\n')
    assert experiment_config.load_config(path).attempted == "excluded"

    with pytest.raises(experiment_config.ConfigError, match="Attempted"):
        experiment_config.load_config(_write(tmp_path, text + 'attempted = "x"\n'))


def test_config_with_unknown_model_is_rejected(tmp_path: Path) -> None:
    text = E01.read_text(encoding="utf-8").replace('"logreg",', '"svm",')

    with pytest.raises(experiment_config.ConfigError, match="svm"):
        experiment_config.load_config(_write(tmp_path, text))


def _small_config(**overrides) -> experiment_config.ExperimentConfig:
    settings = {
        "id": "T01",
        "title": "test",
        "research_question": "RQ1",
        "splits": ("time_block", "day_forward"),
        "feature_set": "behavioural",
        "models": ("numpy_logreg", "xgboost"),
        "seeds": (1, 2),
        "target_fprs": (0.05, 0.01),
    }
    return experiment_config.ExperimentConfig(**{**settings, **overrides})


@pytest.fixture(scope="module")
def capture_and_loader(tmp_path_factory):
    """A synthetic capture with saved splits for seeds 1 and 2."""
    flows = make_capture()
    hashes = row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    base = tmp_path_factory.mktemp("splits")
    for seed in (1, 2):
        built, _ = splits.build_all(flows, seed, feature_hashes=hashes)
        for split in built:
            seen = splits.seen_in_train(split.partition, hashes)
            splits.save(split, flows, seen, splits.seed_dir(base, seed), "abc")

    def load_split(name: str, seed: int) -> splits.LoadedSplit:
        return splits.load(splits.seed_dir(base, seed), name, flows, "abc")

    return flows, load_split


@pytest.fixture
def clean_commit(monkeypatch):
    state = {"commit": "abc123", "dirty": False}
    monkeypatch.setattr(runner, "git_state", lambda outputs=None: dict(state))
    return state


def test_experiment_writes_a_record_per_split_model_and_seed(
    capture_and_loader, tmp_path: Path, clean_commit
) -> None:
    flows, load_split = capture_and_loader

    records = runner.run_experiment(_small_config(), flows, load_split, "abc", tmp_path)

    assert len(records) == 2 * 2 * 2
    record = read_json(tmp_path / "runs" / "day_forward" / "xgboost_seed2.json")
    assert record["seed"] == record["split_params"]["seed"] == 2
    assert record["environment"]["git"] == clean_commit
    assert set(record["test"]) == {"all", "unseen_vectors", "by_day"}
    assert list(record["test"]["by_day"]) == ["wednesday", "thursday", "friday"]
    numpy_record = read_json(
        tmp_path / "runs" / "time_block" / "numpy_logreg_seed1.json"
    )
    expected = {"n_iter", "max_iter", "final_loss", "gradient_norm"}
    assert expected <= numpy_record["training"].keys()

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| time_block |" in summary and "| day_forward |" in summary
    assert "±" in summary  # two seeds give a spread
    assert "per test day" in summary
    assert "(n≈" in summary


def test_resume_reuses_records_from_the_same_clean_commit(
    capture_and_loader, tmp_path: Path, clean_commit
) -> None:
    flows, load_split = capture_and_loader
    config = _small_config(splits=("time_block",), models=("numpy_logreg",), seeds=(1,))
    runner.run_experiment(config, flows, load_split, "abc", tmp_path)
    path = tmp_path / "runs" / "time_block" / "numpy_logreg_seed1.json"
    marked = path.read_text(encoding="utf-8").replace('"T01"', '"marker"')
    path.write_text(marked, encoding="utf-8")

    records = runner.run_experiment(
        config, flows, load_split, "abc", tmp_path, resume=True
    )

    assert records[0]["experiment"] == "marker"  # reused, not recomputed


def test_resume_refuses_records_from_other_code(
    capture_and_loader, tmp_path: Path, clean_commit
) -> None:
    flows, load_split = capture_and_loader
    config = _small_config(splits=("time_block",), models=("numpy_logreg",), seeds=(1,))
    runner.run_experiment(config, flows, load_split, "abc", tmp_path)
    clean_commit["commit"] = "def456"

    with pytest.raises(runner.ResumeError, match="abc123"):
        runner.run_experiment(config, flows, load_split, "abc", tmp_path, resume=True)


def test_thresholds_do_not_depend_on_test_data(capture_and_loader) -> None:
    flows, load_split = capture_and_loader
    split = load_split("time_block", 1)
    config = _small_config()
    altered = flows.copy()
    altered.loc[split.partition == splits.TEST, "flow_duration"] *= 1000

    original = runner.run_one(config, "numpy_logreg", 1, flows, split)
    changed = runner.run_one(config, "numpy_logreg", 1, altered, split)

    assert original["thresholds"] == changed["thresholds"]
    assert original["validation"] == changed["validation"]
    assert original["test"] != changed["test"]


def test_extra_training_flows_change_only_the_training_data(capture_and_loader) -> None:
    flows, load_split = capture_and_loader
    split = load_split("time_block", 1)
    config = _small_config()
    training_attacks = flows[(split.partition == splits.TRAIN) & flows["is_attack"]]
    extra = training_attacks.assign(flow_duration=training_attacks["flow_duration"] * 3)

    plain, _ = runner.train_and_evaluate(config, "numpy_logreg", 1, flows, split)
    record, _ = runner.train_and_evaluate(
        config, "numpy_logreg", 1, flows, split, extra_training=extra
    )

    assert plain["partition_sizes"]["extra_training"] == 0
    assert record["partition_sizes"] == {
        **plain["partition_sizes"],
        "extra_training": len(extra),
    }
    assert (
        record["test"]["all"]["ranking"]["flows"]
        == (plain["test"]["all"]["ranking"]["flows"])
    )
    assert record["thresholds"] != plain["thresholds"]  # a different model


def test_excluded_attempted_flows_leave_every_partition(capture_and_loader) -> None:
    flows, load_split = capture_and_loader
    split = load_split("time_block", 1)
    benign = np.flatnonzero(~flows["is_attack"].to_numpy())
    marked = flows.copy()
    marked.loc[marked.index[benign[::7]], "attempted"] = True
    attempted = marked["attempted"].to_numpy()

    kept, _ = runner.train_and_evaluate(
        _small_config(), "numpy_logreg", 1, marked, split
    )
    excluded, _ = runner.train_and_evaluate(
        _small_config(attempted="excluded"), "numpy_logreg", 1, marked, split
    )
    altered = marked.copy()
    altered.loc[attempted, "flow_duration"] *= 1000
    unaffected, _ = runner.train_and_evaluate(
        _small_config(attempted="excluded"), "numpy_logreg", 1, altered, split
    )

    assert kept["attempted"] == "benign" and excluded["attempted"] == "excluded"
    for name, partition in (
        ("train", splits.TRAIN),
        ("validation", splits.VALIDATION),
        ("test", splits.TEST),
    ):
        removed = int((attempted & (split.partition == partition)).sum())
        assert removed > 0
        assert excluded["partition_sizes"][name] == (
            kept["partition_sizes"][name] - removed
        )
    assert unaffected["thresholds"] == excluded["thresholds"]
    assert json.dumps(unaffected["test"], default=str) == json.dumps(
        excluded["test"], default=str
    )


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_training_diagnostics_reveal_whether_a_model_converged() -> None:
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(0).normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    stopped_early = LogisticRegression(max_iter=2).fit(X, y)

    diagnostics = runner.training_diagnostics(stopped_early)

    assert diagnostics["n_iter"] == diagnostics["max_iter"] == 2


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_state_ignores_results_but_not_code(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "model.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "initial")
    monkeypatch.chdir(repo / "src")  # the check must cover the whole tree
    outputs = repo / "reports" / "experiments"

    assert runner.git_state(outputs)["dirty"] is False

    (outputs / "E02").mkdir(parents=True)
    (outputs / "E02" / "summary.md").write_text("results\n", encoding="utf-8")
    assert runner.git_state(outputs)["dirty"] is False
    assert runner.git_state()["dirty"] is True

    (repo / "notes.txt").write_text("new\n", encoding="utf-8")
    assert runner.git_state(outputs)["dirty"] is True

    (repo / "notes.txt").unlink()
    (repo / "src" / "model.py").write_text("x = 2\n", encoding="utf-8")
    assert runner.git_state(outputs)["dirty"] is True
