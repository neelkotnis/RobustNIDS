"""Checks of the served model built by `robustnids model build`.

They run wherever that model has been built (or downloaded) into models/, and
are skipped elsewhere. The build already verifies the model against its run
record; these tests confirm that the model on disk is still that model and
that its card agrees with the committed record.
"""

import math
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import read_json
from robustnids.data import ingest
from robustnids.data.cicids2017 import DATASET_NAME
from robustnids.serving import build, detector

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "serving" / "random_forest_augmented.toml"
SERVING = build.load_serving_config(CONFIG)
MODEL_DIR = ROOT / "models" / SERVING.name
PROCESSED_DIR = ROOT / "data" / "processed" / DATASET_NAME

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


@pytest.mark.skipif(
    not (PROCESSED_DIR / "friday.parquet").exists(),
    reason="processed CIC-IDS2017 data not available; run 'data ingest'",
)
def test_service_scores_10000_real_flows() -> None:
    """Scores through the API equal the detector's; prints the time taken.

    Run with ``-rP`` to see the timings.
    """
    from fastapi.testclient import TestClient

    from robustnids.serving import api

    loaded = detector.load(MODEL_DIR)
    flows = ingest.load_processed(PROCESSED_DIR).sample(10_000, random_state=0)
    records = flows[loaded.features].astype(float).to_dict(orient="records")
    payload = {
        "flows": [
            {k: (None if math.isnan(v) or math.isinf(v) else v) for k, v in r.items()}
            for r in records
        ]
    }
    client = TestClient(api.create_app(loaded))

    started = time.perf_counter()
    response = client.post("/score", json=payload)
    total_ms = (time.perf_counter() - started) * 1e3

    assert response.status_code == 200
    body = response.json()
    expected = loaded.score(flows)
    np.testing.assert_array_equal(
        [r["score"] for r in body["results"]], expected["score"]
    )
    for flag in detector.FLAGS:
        assert [r[flag] for r in body["results"]] == expected[flag].tolist()
    print(
        f"10,000 flows: {body['scoring_ms']:.0f} ms scoring, {total_ms:.0f} ms for the "
        "whole request"
    )
