from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import flow_from_packets, flows_frame
from robustnids.adversarial import assumptions

# (seconds, direction, payload bytes). Handshake and ACK packets carry no payload.
HTTP_REQUEST = [
    (0.000, "f", 0),
    (0.001, "b", 0),
    (0.002, "f", 0),
    (0.003, "f", 420),
    (0.010, "b", 1460),
    (0.011, "b", 300),
    (0.012, "f", 0),
]
SYN_PROBE = [(0.0, "f", 0), (0.0002, "b", 0)]
TWO_DATA_PACKETS = [(0.0, "f", 100), (0.5, "f", 300)]
UPLOAD = [(0.0, "f", 512), (0.2, "f", 1024), (0.4, "b", 0), (0.6, "f", 64)]


def _flows() -> pd.DataFrame:
    return flows_frame(
        [
            flow_from_packets(p)
            for p in (HTTP_REQUEST, SYN_PROBE, TWO_DATA_PACKETS, UPLOAD)
        ]
    )


def _share(checks: pd.DataFrame, prefix: str) -> pd.Series:
    return checks.loc[checks.index.str.startswith(prefix), "share_holding"]


def test_every_check_holds_for_flows_built_as_the_threat_model_assumes() -> None:
    checks = assumptions.consistency_checks(_flows())
    population = checks.index.str.contains("population")
    defined = checks["rows_checked"] > 0
    assert (checks.loc[~population & defined, "share_holding"] == 1.0).all()


def test_a2_tells_sample_from_population_standard_deviation() -> None:
    checks = assumptions.consistency_checks(_flows())
    fwd = checks.loc[checks.index.str.startswith("A2 fwd")]
    assert fwd["rows_checked"].tolist() == [1, 1]  # only TWO_DATA_PACKETS
    assert fwd["share_holding"].tolist() == [1.0, 0.0]


def test_a4_detects_a_minimum_that_ignores_empty_packets() -> None:
    flows = _flows()
    flows.loc[0, "fwd_packet_length_min"] = 420.0  # HTTP_REQUEST has empty packets
    checks = assumptions.consistency_checks(flows)
    first = checks.loc["A4: forward minimum is 0 when some forward packet is empty"]
    assert first["rows_checked"] == 2  # HTTP_REQUEST and SYN_PROBE
    assert first["rows_holding"] == 1


def test_a5_detects_a_variance_that_is_not_pooled_over_both_directions() -> None:
    flows = _flows()
    flows.loc[0, "packet_length_variance"] = flows.loc[0, "fwd_packet_length_std"] ** 2
    checks = assumptions.consistency_checks(flows)
    assert (
        checks.loc[
            "A5: packet_length_variance is the pooled sample variance", "rows_holding"
        ]
        == 3
    )


def test_a6_detects_subflow_bytes_that_differ_from_the_total() -> None:
    flows = _flows()
    flows.loc[3, "subflow_fwd_bytes"] = flows.loc[3, "subflow_fwd_bytes"] / 2
    assert (
        _share(assumptions.consistency_checks(flows), "A6: subflow_fwd_bytes") < 1
    ).all()


def test_a11_checks_only_flows_with_bulks() -> None:
    flows = _flows()
    flows.loc[3, ["fwd_packet_per_bulk_avg", "fwd_bytes_per_bulk_avg"]] = [4.0, 2.0]
    row = assumptions.consistency_checks(flows).loc[
        "A11 fwd: bytes per bulk at least packets per bulk"
    ]
    assert (row["rows_checked"], row["rows_holding"]) == (1, 0)


def test_exporter_facts_bound_the_timing_thresholds() -> None:
    flows = _flows()
    # UPLOAD becomes a flow with one idle period and a second subflow.
    flows.loc[3, ["idle_max", "idle_min", "flow_iat_max"]] = [6e6, 6e6, 6e6]
    flows.loc[3, "subflow_fwd_packets"] = 1.5
    facts = assumptions.exporter_facts(flows)

    assert facts["a1_tcp_flows_with_zero_length_forward_packet"] == 2
    assert facts["a1_smallest_positive_forward_length"] == 64.0
    assert facts["a7_flows_with_idle_periods"] == 1
    assert facts["a7_smallest_idle_min_s"] == pytest.approx(6.0)
    assert facts["a7_largest_gap_without_idle_s"] == pytest.approx(0.5)
    assert facts["a7_smallest_largest_gap_with_several_subflows_s"] == pytest.approx(
        6.0
    )
    assert facts["a7_largest_gap_with_one_subflow_s"] == pytest.approx(0.5)
    assert facts["a8_longest_flow_s"] == pytest.approx(0.6)


def test_family_table_reports_sources_payload_and_reach() -> None:
    flows = flows_frame(
        [flow_from_packets(p) for p in (SYN_PROBE, SYN_PROBE, SYN_PROBE, UPLOAD)],
        families=["port_scan", "port_scan", "port_scan", "benign"],
        sources=["172.16.0.1", "172.16.0.1", "192.168.10.8", "192.168.10.5"],
    )
    table = assumptions.family_table(flows)

    assert table.index.tolist() == ["port_scan"]
    row = table.loc["port_scan"]
    assert row["flows"] == 3
    assert row["top_sources"] == "172.16.0.1 (66.7%), 192.168.10.8 (33.3%)"
    assert row["share_with_forward_payload"] == 0.0
    assert row["share_with_two_or_more_packets"] == 1.0


def test_report_is_written_with_every_section(tmp_path: Path) -> None:
    flows = flows_frame(
        [flow_from_packets(p) for p in (HTTP_REQUEST, UPLOAD)],
        families=["dos", "benign"],
    )
    report = assumptions.run_checks(flows)
    assumptions.write_report(report, "abc123", tmp_path)

    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    for heading in (
        "Consistency checks",
        "Exporter facts",
        "Diagnostics",
        "Attack families",
    ):
        assert f"## {heading}" in text
    assert "`abc123`" in text
    assert "| a1_tcp_flows | 2 |" in text  # counts stay integers
    assert (tmp_path / "tables" / "checks.csv").exists()
    assert np.isfinite(pd.read_csv(tmp_path / "tables" / "families.csv")["flows"]).all()


def test_diagnostics_recognise_an_exporter_that_skips_the_first_packet() -> None:
    flows = _flows()
    # TWO_DATA_PACKETS and UPLOAD: the first forward packet carries payload.
    flows.loc[[2, 3], "fwd_act_data_pkts"] -= 1
    single = flows_frame([flow_from_packets([(0.0, "f", 40), (0.1, "b", 0)])])
    single["fwd_act_data_pkts"] = 0.0
    diagnostics = assumptions.diagnostics(pd.concat([flows, single], ignore_index=True))

    assert diagnostics["a3_flows_where_every_forward_packet_has_payload"] == 3
    assert diagnostics["a3_of_which_act_equals_packets_minus_1"] == 1.0
    assert diagnostics["a3_flows_with_forward_bytes_but_act_0"] == 1
    assert diagnostics["a3_of_which_bytes_equal_forward_max"] == 1.0


def test_diagnostics_relate_zero_subflows_to_gaps_above_one_second() -> None:
    flows = _flows()
    flows["subflow_fwd_packets"] = 0.0  # every gap in these flows is below 1 s
    flows.loc[3, ["flow_iat_max", "subflow_fwd_packets"]] = [2e6, 1.5]
    diagnostics = assumptions.diagnostics(flows)

    assert diagnostics["a6_share_0_when_no_gap_above_1s"] == 1.0
    assert diagnostics["a6_share_0_when_a_gap_above_1s"] == 0.0
    assert diagnostics["a6_packets_per_subflow_packet_common_values"] == "2 (100.0%)"


def test_subflow_profile_compares_flows_with_and_without_subflows() -> None:
    flows = _flows()  # four flows, all with forward packets
    flows["subflow_fwd_packets"] = [0.0, 0.0, 1.0, 1.0]
    flows.loc[[2, 3], "flow_iat_min"] = 2e6
    table = assumptions.subflow_profile(flows)

    assert table.loc["flows"].tolist() == [2, 2]
    assert table.loc["with every gap above 1 s"].tolist() == [0.0, 1.0]
    assert table.loc["with subflow_fwd_packets equal to 1"].tolist() == [0.0, 1.0]


def test_a12_checks_tcp_flow_time_against_duration() -> None:
    flows = _flows()  # flow_from_packets sets total_tcp_flow_time to the duration
    flows.loc[3, "total_tcp_flow_time"] = flows.loc[3, "flow_duration"] * 2
    checks = assumptions.consistency_checks(flows)
    equal = checks.loc["A12: TCP total_tcp_flow_time equals flow_duration"]
    assert (equal["rows_checked"], equal["rows_holding"]) == (4, 3)
    assert (
        checks.loc[
            "A12: TCP total_tcp_flow_time is at most flow_duration", "rows_holding"
        ]
        == 3
    )
