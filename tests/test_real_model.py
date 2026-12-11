"""Checks of the served model built by `robustnids model build`.

They run wherever that model has been built (or downloaded) into models/, and
are skipped elsewhere. The build already verifies the model against its run
record; these tests confirm that the model on disk is still that model and
that its card agrees with the committed record.
"""

from pathlib import Path

import pytest

from conftest import read_json
from robustnids.serving import build, detector

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "serving" / "random_forest_augmented.toml"
SERVING = build.load_serving_config(CONFIG)
MODEL_DIR = ROOT / "models" / SERVING.name

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(
        not (MODEL_DIR / detector.CARD_FILENAME).exists(),
        reason="served model not built; run 'model build'",
    ),
]


@pytest.fixture(scope="module")
def card() -> dict:
    return detector.read_card(MODEL_DIR)


def test_served_model_loads(card: dict) -> None:
    loaded = detector.load(MODEL_DIR)
    assert loaded.features == card["features"]


def test_card_agrees_with_the_committed_run_record(card: dict) -> None:
    record = read_json(ROOT / card["reference"]["record"])
    assert card["training"]["source_sha256"] == record["source_sha256"]
    assert card["training"]["partition_sizes"] == record["partition_sizes"]
    assert card["reference"]["commit"] == record["environment"]["git"]["commit"]
    for flag, fpr in SERVING.flag_fprs.items():
        key = f"fpr_{fpr:g}"
        point = record["test"]["all"]["operating_points"][key]
        assert card["thresholds"][flag]["threshold"] == record["thresholds"][key]
        assert card["thresholds"][flag]["test_recall"] == point["recall"]
