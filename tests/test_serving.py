import copy
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_consistent_capture
from robustnids import cli
from robustnids.adversarial import defences
from robustnids.data import cicids2017 as schema
from robustnids.experiments import config as experiment_config
from robustnids.experiments import runner
from robustnids.serving import build, detector
from robustnids.serving.detector import FLAGS, ModelFileError

REPO = Path(__file__).resolve().parents[1]
SOURCE = "0" * 64
FEATURES = list(schema.FLOW_FEATURE_COLUMNS)

EXPERIMENT = experiment_config.ExperimentConfig(
    id="T09",
    title="test",
    research_question="RQ4",
    splits=("time_block",),
    feature_set="behavioural",
    models=("random_forest",),
    seeds=(1,),
    target_fprs=(0.05, 0.01, 0.1),
    defence="augmentation",
)
SERVING = build.ServingConfig(
    name="test-detector",
    description="test",
    experiment=Path("configs/experiments/T09.toml"),
    model="random_forest",
    seed=1,
    split="time_block",
    alert_fpr=0.05,
    strict_alert_fpr=0.01,
    review_fpr=0.1,
    limitations=("Synthetic data only.",),
)
REFERENCE_FILE = Path(
    "reports/experiments/T09/runs/time_block/random_forest_seed1.json"
)


def _environment(dirty: bool = False) -> dict:
    env = runner.environment()
    env["git"] = {"commit": "a" * 40, "dirty": dirty}
    return env


@pytest.fixture(scope="module")
def capture():
    return make_consistent_capture()


@pytest.fixture(scope="module")
def reference(capture) -> dict:
    """The run record the experiment would have written for this run."""
    flows, split = capture
    record, _ = defences.train(EXPERIMENT, "random_forest", 1, flows, split)
    record["source_sha256"] = SOURCE
    record["environment"] = _environment()
    return json.loads(json.dumps(runner._json_safe(record)))


@pytest.fixture(scope="module")
def built(capture, reference) -> tuple[object, dict]:
    flows, split = capture
    return build.build(
        SERVING,
        EXPERIMENT,
        flows,
        split,
        SOURCE,
        reference,
        REFERENCE_FILE,
        _environment(),
    )


@pytest.fixture
def model_dir(built, capture, reference, tmp_path: Path) -> Path:
    model, card = built
    flows, split = capture
    build.save_verified(
        model, card, tmp_path / "model", SERVING, flows, split, reference
    )
    return tmp_path / "model"


def test_build_reproduces_the_run_and_records_where_it_came_from(
    built, reference
) -> None:
    _, card = built
    assert card["features"] == FEATURES
    assert card["training"]["source_sha256"] == SOURCE
    assert card["training"]["added_training_flows"] == reference["defence"]["added"]
    assert card["reference"] == {
        "record": REFERENCE_FILE.as_posix(),
        "commit": "a" * 40,
        "reproduced": True,
    }
    assert card["built"]["libraries"] == runner.environment()["libraries"]
    for flag, fpr in SERVING.flag_fprs.items():
        key = f"fpr_{fpr:g}"
        entry = card["thresholds"][flag]
        assert entry["threshold"] == reference["thresholds"][key]
        point = reference["test"]["all"]["operating_points"][key]
        assert entry["test_recall"] == point["recall"]
        assert entry["test_false_positive_rate"] == point["false_positive_rate"]
    assert card["limitations"] == ["Synthetic data only."]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["test"]["all"]["operating_points"]["fpr_0.05"].update(
            false_positives=r["test"]["all"]["operating_points"]["fpr_0.05"][
                "false_positives"
            ]
            + 1
        ),
        lambda r: r["thresholds"].update(
            {"fpr_0.01": r["thresholds"]["fpr_0.01"] + 1e-6}
        ),
        lambda r: r["partition_sizes"].update(train=r["partition_sizes"]["train"] - 1),
        lambda r: r["defence"].update(added=r["defence"]["added"] + 1),
        lambda r: r.update(source_sha256="1" * 64),
    ],
    ids=["confusion count", "threshold", "partition", "defence", "source"],
)
def test_build_refuses_a_model_that_differs_from_its_record(
    capture, reference, change
) -> None:
    altered = copy.deepcopy(reference)
    change(altered)
    flows, split = capture
    with pytest.raises(build.ReproductionError, match="does not reproduce"):
        build.build(
            SERVING,
            EXPERIMENT,
            flows,
            split,
            SOURCE,
            altered,
            REFERENCE_FILE,
            _environment(),
        )


def test_build_refuses_a_record_from_uncommitted_code(capture, reference) -> None:
    altered = copy.deepcopy(reference)
    altered["environment"]["git"]["dirty"] = True
    flows, split = capture
    with pytest.raises(build.ReproductionError, match="clean commit"):
        build.build(
            SERVING,
            EXPERIMENT,
            flows,
            split,
            SOURCE,
            altered,
            REFERENCE_FILE,
            _environment(),
        )


def test_differences_are_empty_for_identical_records(reference) -> None:
    assert build.differences(copy.deepcopy(reference), reference) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": 2}, "seed 2"),
        ({"model": "xgboost"}, "model 'xgboost'"),
        ({"review_fpr": 0.2}, "review false-positive rate 0.2"),
    ],
)
def test_serving_config_must_name_a_run_of_the_experiment(change, message) -> None:
    serving = build.ServingConfig(**{**SERVING.__dict__, **change})
    with pytest.raises(ValueError, match=message):
        serving.check_against(EXPERIMENT)


def test_committed_serving_config_names_a_recorded_run() -> None:
    path = REPO / "configs" / "serving" / "random_forest_augmented.toml"
    serving = build.load_serving_config(path)
    experiment = experiment_config.load_config(REPO / serving.experiment)
    serving.check_against(experiment)
    record = build.reference_path(
        REPO / "reports" / "experiments", experiment.id, serving
    )
    assert record.is_file()
    assert not json.loads(record.read_text(encoding="utf-8"))["environment"]["git"][
        "dirty"
    ]


def test_saved_model_scores_the_test_partition_as_recorded(
    model_dir: Path, capture, reference
) -> None:
    flows, split = capture
    loaded = detector.load(model_dir)
    assert build.served_differences(loaded, SERVING, flows, split, reference) == []


def test_saving_a_model_that_scores_differently_leaves_nothing_loadable(
    built, capture, reference, tmp_path: Path
) -> None:
    model, card = built
    flows, split = capture
    altered = copy.deepcopy(reference)
    altered["test"]["all"]["operating_points"]["fpr_0.1"]["true_positives"] += 1
    with pytest.raises(build.ReproductionError, match="served review true_positives"):
        build.save_verified(model, card, tmp_path / "m", SERVING, flows, split, altered)
    with pytest.raises(ModelFileError, match="not found"):
        detector.load(tmp_path / "m")


def test_scores_are_deterministic_and_flags_use_the_frozen_thresholds(
    built, model_dir: Path, capture
) -> None:
    model, card = built
    flows, _ = capture
    loaded = detector.load(model_dir)

    scored = loaded.score(flows)
    np.testing.assert_array_equal(scored["score"], loaded.score(flows)["score"])
    np.testing.assert_allclose(
        scored["score"], model.predict_proba(flows[FEATURES])[:, 1], rtol=0, atol=1e-12
    )
    for flag in FLAGS:
        threshold = card["thresholds"][flag]["threshold"]
        expected = scored["score"] > threshold + detector.TIE_TOLERANCE
        np.testing.assert_array_equal(scored[flag], expected)
    assert scored["alert"].any() and not scored["alert"].all()


def test_scoring_accepts_missing_and_infinite_values(model_dir: Path, capture) -> None:
    flows, _ = capture
    loaded = detector.load(model_dir)
    sample = flows[FEATURES].head(3).copy()
    sample.iloc[0, 0] = np.nan
    sample["flow_bytes_per_s"] = np.inf
    assert loaded.score(sample)["score"].between(0, 1).all()


def test_scoring_requires_every_feature(model_dir: Path, capture) -> None:
    flows, _ = capture
    loaded = detector.load(model_dir)
    with pytest.raises(ValueError, match="flow_duration"):
        loaded.score(flows[FEATURES].drop(columns="flow_duration"))


def test_saved_card_records_the_model_file(model_dir: Path) -> None:
    card = json.loads((model_dir / detector.CARD_FILENAME).read_text(encoding="utf-8"))
    model_file = model_dir / detector.MODEL_FILENAME
    assert card["card_version"] == detector.CARD_VERSION
    assert card["file"]["size_bytes"] == model_file.stat().st_size
    assert len(card["file"]["sha256"]) == 64


def test_a_changed_model_file_is_never_loaded(model_dir: Path) -> None:
    with (model_dir / detector.MODEL_FILENAME).open("ab") as handle:
        handle.write(b"\0")
    with pytest.raises(ModelFileError, match="does not match the SHA-256"):
        detector.load(model_dir)


def test_a_model_without_its_card_is_never_loaded(model_dir: Path) -> None:
    (model_dir / detector.CARD_FILENAME).unlink()
    with pytest.raises(ModelFileError, match="not found"):
        detector.load(model_dir)


def test_a_model_built_with_other_library_versions_is_not_loaded(
    model_dir: Path,
) -> None:
    card_path = model_dir / detector.CARD_FILENAME
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["built"]["libraries"]["scikit-learn"] = "0.1"
    card_path.write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ModelFileError, match="scikit-learn 0.1"):
        detector.load(model_dir)


def test_model_check_command_reports_a_changed_file(model_dir: Path) -> None:
    assert cli.main(["model", "check", str(model_dir)]) == cli.EXIT_OK
    with (model_dir / detector.MODEL_FILENAME).open("ab") as handle:
        handle.write(b"\0")
    assert cli.main(["model", "check", str(model_dir)]) == cli.EXIT_VERIFICATION_FAILED


def _write_configs(tmp_path: Path, reference: dict) -> Path:
    experiment = tmp_path / "T09.toml"
    experiment.write_text(
        "\n".join(
            [
                'id = "T09"',
                'title = "test"',
                'research_question = "RQ4"',
                'splits = ["time_block"]',
                'feature_set = "behavioural"',
                'models = ["random_forest"]',
                "seeds = [1]",
                "target_fprs = [0.05, 0.01, 0.1]",
                'defence = "augmentation"',
            ]
        ),
        encoding="utf-8",
    )
    serving = tmp_path / "serving.toml"
    serving.write_text(
        "\n".join(
            [
                'name = "test-detector"',
                'description = "test"',
                f"experiment = {json.dumps(experiment.as_posix())}",
                'model = "random_forest"',
                "seed = 1",
                'split = "time_block"',
                "alert_fpr = 0.05",
                "strict_alert_fpr = 0.01",
                "review_fpr = 0.1",
                'limitations = ["Synthetic data only."]',
            ]
        ),
        encoding="utf-8",
    )
    record = tmp_path / "reports" / "T09" / "runs" / "time_block"
    record.mkdir(parents=True)
    (record / "random_forest_seed1.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    return serving


@pytest.mark.parametrize("dirty", [False, True])
def test_model_build_command(
    capture, reference, tmp_path: Path, monkeypatch, dirty: bool
) -> None:
    flows, split = capture
    serving = _write_configs(tmp_path, reference)
    monkeypatch.setattr(cli, "_load_labelled", lambda dataset, path: (flows, SOURCE))
    monkeypatch.setattr(cli.splits, "load", lambda *args: split)
    env = _environment(dirty)
    monkeypatch.setattr(cli.runner, "environment", lambda: env)
    models = tmp_path / "models"
    arguments = ["model", "build", str(serving), "--out-dir", str(models)]
    arguments += ["--reports-dir", str(tmp_path / "reports")]

    status = cli.main(arguments)

    if dirty:
        assert status == cli.EXIT_ERROR
        assert not models.exists()
    else:
        assert status == cli.EXIT_OK
        card = detector.load(models / "test-detector").card
        assert card["built"]["commit"] == "a" * 40
        assert card["reference"]["record"].endswith(
            "T09/runs/time_block/random_forest_seed1.json"
        )
