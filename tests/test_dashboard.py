import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from conftest import make_consistent_capture
from robustnids.adversarial import attack, comparison, perturb
from robustnids.adversarial.constraints import satisfies_constraints
from robustnids.data import cicids2017 as schema
from robustnids.experiments import runner
from robustnids.models.registry import build_model, fit_model
from robustnids.serving import api, detector, evasion, results, samples
from robustnids.serving.client import ServiceClient, ServiceError
from robustnids.splits import TEST

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "experiments"
CONFIGS = ROOT / "configs" / "experiments"
DASHBOARD = ROOT / "src" / "robustnids" / "serving" / "dashboard.py"
FEATURES = list(schema.FLOW_FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def capture():
    return make_consistent_capture()


@pytest.fixture(scope="module")
def model_dir(capture, tmp_path_factory) -> Path:
    flows, split = capture
    train = split.partition != TEST
    model = build_model("random_forest", "behavioural", 1)
    fit_model(model, flows.loc[train, FEATURES], flows.loc[train, "is_attack"])
    card = {
        "name": "test-detector",
        "description": "Random forest on synthetic flows",
        "built": {
            "commit": "c" * 40,
            "dirty": False,
            "libraries": runner.environment()["libraries"],
        },
        "features": FEATURES,
        "thresholds": {
            "alert": {"threshold": 0.5},
            "strict_alert": {"threshold": 0.9},
            "review": {"threshold": 0.1},
        },
    }
    directory = tmp_path_factory.mktemp("model")
    detector.save(model, card, directory)
    return directory


@pytest.fixture(scope="module")
def service(model_dir) -> str:
    """The real service, on a free local port, for the module's tests."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = api.create_app(detector.load(model_dir))
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the test service did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def sample_file(capture, tmp_path_factory) -> Path:
    flows, split = capture
    path = tmp_path_factory.mktemp("sample") / "sample.csv"
    samples.draw_sample(flows, split, FEATURES, benign=150, per_family=20).to_csv(
        path, index=False
    )
    return path


# Results: read from the committed run records.


def test_runs_cover_every_record() -> None:
    table = results.runs(REPORTS, CONFIGS)
    assert len(table) == len(list(REPORTS.glob("*/runs/**/*_seed*.json")))
    assert set(table["dataset"]) == {"cicids2017_improved", "unsw_nb15"}
    e02 = results.by_split(table, "E02")
    assert len(e02) == 16  # four splits by four models
    assert (e02["seeds"] == 3).all()
    assert (e02["recall_min"] <= e02["recall"]).all()
    assert (e02["recall"] <= e02["recall_max"]).all()


def test_held_out_recall_is_the_mean_over_seeds() -> None:
    table = results.runs(REPORTS, CONFIGS)
    summary = results.by_held_out_family(table, "E06c")
    row = summary[
        (summary["held_out"] == "botnet") & (summary["model"] == "random_forest")
    ]
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(
            REPORTS.glob("E06c/runs/loo_botnet/random_forest_seed*.json")
        )
    ]
    expected = np.mean(
        [r["test"]["all"]["operating_points"]["fpr_0.01"]["recall"] for r in records]
    )
    assert row["recall"].item() == pytest.approx(expected)


def test_robust_recall_grid_matches_the_defence_comparison() -> None:
    grid = results.robust_recall(REPORTS, "E05c", "random_forest")
    assert len(grid) == len(attack.DILATIONS) * len(attack.PADDINGS)
    full = grid[(grid["dilation"] == 10.0) & (grid["padding"] == 1024)]
    summary = comparison.summarise(REPORTS)
    expected = summary["D2 perturbation augmentation", "random_forest"]["Attacked"]
    assert full["recall"].item() == pytest.approx(expected)


def test_defence_table_has_every_model_and_defence() -> None:
    table = results.defences(REPORTS)
    assert len(table) == len(comparison.MODELS) * len(comparison.DEFENCE_EXPERIMENTS)
    assert list(table.columns[2:]) == list(comparison.COLUMNS)


# The sample file, the client and the evasion grid.


def test_sample_holds_capped_labelled_test_flows(capture, sample_file) -> None:
    flows, split = capture
    sample = pd.read_csv(sample_file)
    assert list(sample.columns) == ["flow_id", *FEATURES, *samples.EXTRA_COLUMNS]
    assert (split.partition[sample["flow_id"]] == TEST).all()
    counts = sample["family"].value_counts()
    assert counts["benign"] <= 150
    assert counts.drop("benign").max() <= 20
    original = flows.iloc[sample["flow_id"]]
    np.testing.assert_array_equal(
        sample["family"], original["family"].astype(str).to_numpy()
    )


def test_client_scores_in_batches_as_the_detector_does(
    service, model_dir, sample_file
) -> None:
    sample = pd.read_csv(sample_file)
    scored = ServiceClient(service).score(sample, batch_size=40)
    expected = detector.load(model_dir).score(sample)
    assert scored.index.equals(sample.index)
    np.testing.assert_array_equal(scored["score"], expected["score"])
    for flag in detector.FLAGS:
        assert scored[flag].tolist() == expected[flag].tolist()


def test_client_explains_rejections_and_an_absent_service(service) -> None:
    with pytest.raises(ServiceError, match="Rejected by the service: body / flows"):
        ServiceClient(service)._request("/score", {"flows": [{"flow_duration": 1}]})
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        unused = probe.getsockname()[1]
    with pytest.raises(ServiceError, match="not reachable"):
        ServiceClient(f"http://127.0.0.1:{unused}", timeout=2).health()


def test_perturbation_grid_recomputes_allowed_flows_exactly(capture) -> None:
    flows, _ = capture
    attacks = flows[flows["is_attack"]]
    flow = attacks.iloc[[0]][[*FEATURES, "protocol"]]
    grid, perturbed = evasion.perturbation_grid(flow)

    assert len(grid) == len(attack.DILATIONS) * len(attack.PADDINGS)
    assert grid.loc[0, "status"] == evasion.ORIGINAL
    pd.testing.assert_frame_equal(perturbed.loc[[0]], flow.set_axis([0]))
    allowed = grid.index[grid["status"] == evasion.ALLOWED]
    assert len(allowed) > 0
    assert list(perturbed.index) == [0, *allowed]
    assert satisfies_constraints(perturbed.loc[allowed]).all()
    for row in allowed:
        pair = perturb.Perturbation(grid.loc[row, "dilation"], grid.loc[row, "padding"])
        expected, _ = perturb.apply(flow, pair)
        pd.testing.assert_frame_equal(perturbed.loc[[row]], expected.set_axis([row]))


def test_cheapest_evasion_follows_the_cost_order() -> None:
    grid = pd.DataFrame(
        {
            "dilation": [1.0, 1.0, 1.1, 1.1],
            "padding": [0, 8, 0, 8],
            "status": [
                evasion.ORIGINAL,
                evasion.NOT_ALLOWED,
                evasion.ALLOWED,
                evasion.ALLOWED,
            ],
            "alert": [True, None, True, False],
        }
    )
    assert evasion.cheapest_evasion(grid, "alert")["padding"] == 8
    assert evasion.cheapest_evasion(grid.assign(alert=[False] * 4), "alert") is None


# The pages, run by Streamlit's test harness.


def _app(monkeypatch, service: str, sample_file: Path) -> AppTest:
    monkeypatch.setenv("ROBUSTNIDS_SERVICE_URL", service)
    monkeypatch.setenv("ROBUSTNIDS_SAMPLE", str(sample_file))
    monkeypatch.setenv("ROBUSTNIDS_REPORTS_DIR", str(REPORTS))
    monkeypatch.setenv("ROBUSTNIDS_CONFIGS_DIR", str(CONFIGS))
    return AppTest.from_file(str(DASHBOARD), default_timeout=120)


def test_results_page_renders_every_tab(monkeypatch, service, sample_file) -> None:
    app = _app(monkeypatch, service, sample_file).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert app.selectbox(key="protocol_experiment").value == "E02"


def test_score_page_reports_flags_per_family(monkeypatch, service, sample_file) -> None:
    app = _app(monkeypatch, service, sample_file).run()
    app.sidebar.radio(key="page").set_value("Score flows").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == str(len(pd.read_csv(sample_file)))
    assert [m.label for m in app.metric] == ["Flows", "Alert", "Strict alert", "Review"]
    assert any("family" in frame.value.columns for frame in app.dataframe)


def test_evade_page_scores_the_chosen_perturbation(
    monkeypatch, service, sample_file
) -> None:
    app = _app(monkeypatch, service, sample_file).run()
    app.sidebar.radio(key="page").set_value("Evade").run()
    assert not app.exception
    assert app.metric[0].label == "Original score"
    app.select_slider[0].set_value(2.0).run()
    assert not app.exception
    assert app.metric[1].label.startswith("Score at 2× slower") or (
        app.metric[1].value == "—"
    )


def test_pages_explain_a_missing_service(monkeypatch, sample_file) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        unused = probe.getsockname()[1]
    app = _app(monkeypatch, f"http://127.0.0.1:{unused}", sample_file).run()
    app.sidebar.radio(key="page").set_value("Score flows").run()
    assert not app.exception
    assert "not reachable" in app.error[0].value


def test_dashboard_command_needs_the_repository_folders(tmp_path: Path) -> None:
    from robustnids import cli

    missing = tmp_path / "reports"
    assert cli.main(["dashboard", "--reports-dir", str(missing)]) == cli.EXIT_ERROR


def test_missing_configurations_are_explained(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="top folder"):
        results.runs(REPORTS, tmp_path)


def test_reasons_name_each_failed_condition(capture) -> None:
    flows, _ = capture
    flow = flows[flows["is_attack"]].iloc[[0]][[*FEATURES, "protocol"]].copy()
    assert evasion.reasons(flow, 1.1, 8) == []

    flow["idle_max"] = 1.0
    flow["fwd_packet_length_max"] = 1_400.0
    found = evasion.reasons(flow, 2.0, 512)
    assert any("idle periods" in reason for reason in found)
    assert any("1,460 bytes" in reason for reason in found)
    assert evasion.reasons(flow, 1.0, 8) == []  # padding 8 still fits


def test_allowed_is_every_named_check(capture) -> None:
    flows, _ = capture
    for dilation in attack.DILATIONS[1:]:
        checks = perturb.dilation_checks(flows, dilation)
        expected = np.logical_and.reduce(list(checks.values()))
        assert (perturb.dilation_allowed(flows, dilation) == expected).all()
    for padding in attack.PADDINGS[1:]:
        checks = perturb.padding_checks(flows, padding)
        expected = np.logical_and.reduce(list(checks.values()))
        assert (perturb.padding_allowed(flows, padding) == expected).all()


def test_a_score_change_that_rounds_to_zero_is_not_shown() -> None:
    assert evasion.score_change(0.0) is None
    assert evasion.score_change(0.0004) is None
    assert evasion.score_change(-0.0004) is None
    assert evasion.score_change(0.0006) == "+0.001"
    assert evasion.score_change(-0.25) == "-0.250"
