from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_flows
from robustnids.data import audit
from robustnids.data import cicids2017 as schema


def _with_duplicates():
    """Rows 0-2 share one feature vector (labels A, A, B); the rest are unique."""
    flows = make_flows(10)
    features = list(schema.FLOW_FEATURE_COLUMNS)
    flows.loc[1, features] = flows.loc[0, features].to_numpy()
    flows.loc[2, features] = flows.loc[0, features].to_numpy()
    flows.loc[[0, 1], "label"] = "PortScan"
    flows.loc[2, "label"] = "BENIGN"
    return flows


def test_duplicate_analysis_counts_repeats_and_conflicts() -> None:
    facts, per_label, conflicts = audit.duplicate_analysis(_with_duplicates())

    assert facts["rows"] == 10
    assert facts["distinct_feature_vectors"] == 8
    assert facts["repeated_rows"] == 2
    assert facts["duplicate_groups"] == 1
    assert facts["groups_with_conflicting_labels"] == 1
    assert facts["rows_in_conflicting_groups"] == 3
    assert facts["rows_mixing_benign_and_non_benign"] == 3
    # Only the second PortScan row repeats a vector already seen with its label.
    assert per_label.loc["PortScan", "repeated_within_label"] == 1
    assert per_label.loc["BENIGN", "repeated_within_label"] == 0
    assert conflicts.loc["BENIGN | PortScan"].to_dict() == {"groups": 1, "rows": 3}


def test_identity_checks_hold_for_consistent_flows_and_catch_corruption() -> None:
    flows = make_flows(30)
    assert (audit.identity_checks(flows)["share_holding"] == 1.0).all()

    flows.loc[0, "flow_bytes_per_s"] *= 1.01
    result = audit.identity_checks(flows)

    name = "flow_bytes_per_s = total bytes / duration"
    assert result.loc[name, "rows_holding"] == 29


def test_identity_checks_skip_rows_where_the_definition_is_undefined() -> None:
    flows = make_flows(5)
    flows.loc[0, "flow_duration"] = 0

    result = audit.identity_checks(flows)

    name = "flow_packets_per_s = total packets / duration"
    assert result.loc[name, "rows_not_applicable"] == 1
    assert result.loc[name, "rows_checked"] == 4


def test_value_problems_counts_each_kind_separately() -> None:
    flows = make_flows(5)
    flows.loc[0, "flow_bytes_per_s"] = np.inf
    flows.loc[1, "flow_bytes_per_s"] = -np.inf
    flows.loc[2, "flow_bytes_per_s"] = np.nan
    flows.loc[3, "flow_iat_min"] = -7

    problems = audit.value_problems(flows)

    assert problems.loc["flow_bytes_per_s"].to_dict() == {
        "missing": 1,
        "positive_infinity": 1,
        "negative_infinity": 1,
        "negative_finite": 0,
    }
    assert problems.loc["flow_iat_min", "negative_finite"] == 1
    assert "flow_duration" not in problems.index


def test_constant_features_lists_single_valued_columns() -> None:
    constants = audit.constant_features(make_flows(10))

    assert constants.loc["fwd_urg_flags", "value"] == 0
    assert "flow_duration" not in constants.index


def test_stratified_split_is_deterministic_and_keeps_label_shares() -> None:
    labels = np.array(["BENIGN"] * 90 + ["PortScan"] * 10)

    first = audit.stratified_random_split(labels, 0.2, seed=7)
    second = audit.stratified_random_split(labels, 0.2, seed=7)

    assert np.array_equal(first, second)
    assert first[:90].sum() == 18
    assert first[90:].sum() == 2


@pytest.mark.parametrize(
    ("all_identical", "expected_share"), [(True, 1.0), (False, 0.0)]
)
def test_random_split_overlap_detects_shared_feature_vectors(
    all_identical: bool, expected_share: float
) -> None:
    flows = make_flows(50)
    if all_identical:
        features = list(schema.FLOW_FEATURE_COLUMNS)
        flows.loc[:, features] = flows.loc[[0] * 50, features].to_numpy()

    overlap = audit.random_split_overlap(flows, seed=1)

    assert overlap.loc["identical_feature_vector", "all_test_flows"] == expected_share


def test_random_split_overlap_separates_host_pairs_from_flows() -> None:
    flows = make_flows(50)
    flows["src_ip"] = "172.16.0.1"  # one source, as seen behind the capture NAT

    overlap = audit.random_split_overlap(flows, seed=1)

    assert overlap.loc["same_host_pair", "all_test_flows"] == 1.0
    assert overlap.loc["same_flow_id", "all_test_flows"] == 0.0


def test_write_report_produces_markdown_and_tables(tmp_path: Path) -> None:
    flows = make_flows(20)
    report = audit.run_audit(flows, seed=3)
    summary = {"dataset": "toy", "source_file": "data.zip", "source_sha256": "abc"}

    audit.write_report(report, summary, tmp_path)

    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "# Data quality audit: toy" in markdown
    assert "## Derived-feature identities" in markdown
    assert (tmp_path / "tables" / "label_counts.csv").exists()
    assert (tmp_path / "facts.json").exists()


def test_markdown_table_keeps_integer_counts_next_to_floats() -> None:
    table = pd.DataFrame({"rows": [1582566], "share": [0.1003]}, index=["BENIGN"])

    markdown = audit.markdown_table(table)

    assert "| BENIGN | 1,582,566 | 0.1003 |" in markdown
