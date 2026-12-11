import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_capture
from robustnids import cli
from robustnids.data import cicids2017 as schema
from robustnids.experiments import runner
from robustnids.models.registry import build_model, fit_model
from robustnids.serving import api, detector

FEATURES = list(schema.FLOW_FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def flows():
    return make_capture()


@pytest.fixture(scope="module")
def served(flows) -> tuple[object, dict]:
    model = build_model("random_forest", "behavioural", 1)
    fit_model(model, flows[FEATURES], flows["is_attack"].to_numpy())
    card = {
        "name": "test-detector",
        "description": "Random forest on synthetic flows",
        "built": {
            "commit": "b" * 40,
            "dirty": False,
            "libraries": runner.environment()["libraries"],
        },
        "features": FEATURES,
        "thresholds": {
            "alert": {"threshold": 0.5},
            "strict_alert": {"threshold": 0.9},
            "review": {"threshold": 0.1},
        },
        "limitations": ["Synthetic data only."],
    }
    return model, card


@pytest.fixture(scope="module")
def client(served) -> TestClient:
    model, card = served
    return TestClient(api.create_app(detector.Detector(model=model, card=card)))


def _payload(frame) -> dict:
    """Flows as JSON-ready dicts; missing and infinite values become null."""
    records = frame[FEATURES].astype(float).to_dict(orient="records")
    return {
        "flows": [
            {k: (None if math.isnan(v) or math.isinf(v) else v) for k, v in r.items()}
            for r in records
        ]
    }


def test_health_names_the_model_and_commit(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "test-detector",
        "commit": "b" * 40,
    }


def test_root_redirects_to_the_documentation(client) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_model_endpoint_returns_the_card(client, served) -> None:
    assert client.get("/model").json() == served[1]


def test_scores_match_the_detector_in_order(client, served, flows) -> None:
    model, card = served
    sample = flows.sample(200, random_state=0)
    response = client.post("/score", json=_payload(sample))
    assert response.status_code == 200
    body = response.json()

    expected = detector.Detector(model=model, card=card).score(sample)
    assert body["model"] == "test-detector"
    assert body["commit"] == "b" * 40
    assert body["flows"] == 200
    assert body["scoring_ms"] >= 0
    results = body["results"]
    np.testing.assert_allclose([r["score"] for r in results], expected["score"])
    for flag in detector.FLAGS:
        assert [r[flag] for r in results] == expected[flag].tolist()
    assert any(r["alert"] for r in results) and not all(r["alert"] for r in results)


def test_null_and_infinity_are_treated_as_missing(client, flows) -> None:
    payload = _payload(flows.head(2))
    payload["flows"][0]["flow_bytes_per_s"] = None
    text = json.dumps(payload).replace(
        '"flow_duration": ' + json.dumps(payload["flows"][1]["flow_duration"]),
        '"flow_duration": Infinity',
        1,
    )
    assert "Infinity" in text
    response = client.post(
        "/score", content=text, headers={"content-type": "application/json"}
    )
    assert response.status_code == 200
    assert all(0 <= r["score"] <= 1 for r in response.json()["results"])


def _rejection(client, payload: dict) -> list[dict]:
    response = client.post("/score", json=payload)
    assert response.status_code == 422
    return response.json()["detail"]


@pytest.mark.parametrize(
    ("change", "field", "error"),
    [
        (lambda flow: flow.pop("flow_duration"), "flow_duration", "missing"),
        (lambda flow: flow.update(src_ip=1.0), "src_ip", "extra_forbidden"),
        (lambda flow: flow.update(flow_duration="12"), "flow_duration", "float_type"),
        (lambda flow: flow.update(flow_duration=True), "flow_duration", "float_type"),
    ],
    ids=["missing", "unknown", "text", "boolean"],
)
def test_invalid_flows_are_rejected_naming_the_flow_and_field(
    client, flows, change, field, error
) -> None:
    payload = _payload(flows.head(3))
    change(payload["flows"][2])
    detail = _rejection(client, payload)
    assert [(d["loc"], d["type"]) for d in detail] == [
        (["body", "flows", 2, field], error)
    ]


def test_empty_and_oversized_batches_are_rejected(client, flows) -> None:
    assert _rejection(client, {"flows": []})[0]["type"] == "too_short"
    one = _payload(flows.head(1))["flows"][0]
    oversized = {"flows": [one] * (api.MAX_FLOWS + 1)}
    assert _rejection(client, oversized)[0]["type"] == "too_long"


def test_documentation_lists_every_feature(client) -> None:
    schema_ = client.get("/openapi.json").json()["components"]["schemas"]["Flow"]
    assert list(schema_["properties"]) == FEATURES
    assert schema_["required"] == FEATURES


def test_serve_command_loads_a_checked_model(
    served, tmp_path: Path, monkeypatch
) -> None:
    model, card = served
    detector.save(model, card, tmp_path / "model")
    started = {}

    def run(app, host, port):
        started.update(app=app, host=host, port=port)

    monkeypatch.setattr("uvicorn.run", run)
    status = cli.main(["serve", "--model-dir", str(tmp_path / "model")])

    assert status == cli.EXIT_OK
    assert (started["host"], started["port"]) == ("127.0.0.1", 8000)
    health = TestClient(started["app"]).get("/health").json()
    assert health["model"] == "test-detector"


def test_serve_command_refuses_a_changed_model(
    served, tmp_path: Path, monkeypatch
) -> None:
    model, card = served
    detector.save(model, card, tmp_path / "model")
    with (tmp_path / "model" / detector.MODEL_FILENAME).open("ab") as handle:
        handle.write(b"\0")
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    assert cli.main(["serve", "--model-dir", str(tmp_path / "model")]) == (
        cli.EXIT_ERROR
    )
