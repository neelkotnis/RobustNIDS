"""Checks of the threat model's assumptions about the flow exporter (A1-A11).

The perturbations in docs/THREAT_MODEL.md recompute features exactly from the
recorded ones. That is only valid if the exporter computed them the way the
recomputation assumes, so each assumption is measured on the real data before
any perturbation is applied. As with the data audit, the report states what
was measured and draws no conclusions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data.audit import markdown_table
from robustnids.data.labels import EVALUATED_FAMILIES

MICROSECONDS = 1e6
# Largest TCP payload in one Ethernet frame: 1,500-byte MTU minus 40 header bytes.
ETHERNET_SEGMENT_PAYLOAD = 1460
TCP = 6
RTOL = 1e-6


@dataclass
class AssumptionReport:
    checks: pd.DataFrame
    facts: dict[str, float | int]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    diagnostics: dict[str, float | int | str] = field(default_factory=dict)


def _close(observed: np.ndarray, expected: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Equal up to rounding: relative to the value, or to the size of its terms."""
    tolerance = RTOL * np.abs(expected) + 1e-9 * np.abs(scale) + 1e-9
    return np.abs(observed - expected) <= tolerance


def _row(check: str, checked: np.ndarray, holds: np.ndarray) -> dict[str, object]:
    n_checked = int(checked.sum())
    n_holding = int((holds & checked).sum())
    return {
        "check": check,
        "rows_checked": n_checked,
        "rows_holding": n_holding,
        "share_holding": n_holding / n_checked if n_checked else float("nan"),
    }


def _sum_of_squares(count: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Sum of squared values from a count, mean and sample standard deviation."""
    return np.maximum(count - 1, 0) * std**2 + count * mean**2


class _Columns:
    """Feature columns as float arrays, converted on first use."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, column: str) -> np.ndarray:
        if column not in self._cache:
            self._cache[column] = self._frame[column].to_numpy(dtype=float)
        return self._cache[column]


def consistency_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """A2-A6, A11 and A12: relationships between recorded features, one row each."""
    f = _Columns(frame)
    n_f, n_b = f["total_fwd_packet"], f["total_bwd_packets"]
    bytes_f, bytes_b = f["total_length_of_fwd_packet"], f["total_length_of_bwd_packet"]
    active_f = f["fwd_act_data_pkts"]
    rows = []

    # A2: with two packets, a sample std is |x1 - x2| / sqrt(2); a population one / 2.
    for direction, count in (("fwd", n_f), ("bwd", n_b)):
        spread = (
            f[f"{direction}_packet_length_max"] - f[f"{direction}_packet_length_min"]
        )
        std = f[f"{direction}_packet_length_std"]
        two = count == 2
        rows.append(
            _row(
                f"A2 {direction}: two-packet std is a sample std",
                two,
                _close(std, spread / np.sqrt(2), spread),
            )
        )
        rows.append(
            _row(
                f"A2 {direction}: two-packet std is a population std",
                two,
                _close(std, spread / 2, spread),
            )
        )

    # A3: data packets are the forward packets with payload.
    has_fwd = n_f > 0
    rows.append(
        _row(
            "A3: fwd_act_data_pkts never exceeds forward packets",
            has_fwd,
            active_f <= n_f,
        )
    )
    rows.append(
        _row(
            "A3: fwd_act_data_pkts is 0 exactly when forward bytes are 0",
            has_fwd,
            (active_f == 0) == (bytes_f == 0),
        )
    )

    # A4: a forward packet without payload makes the forward minimum 0.
    some_empty = has_fwd & (active_f < n_f)
    rows.append(
        _row(
            "A4: forward minimum is 0 when some forward packet is empty",
            some_empty,
            f["fwd_packet_length_min"] == 0,
        )
    )
    all_data = has_fwd & (active_f == n_f)
    rows.append(
        _row(
            "A4: forward minimum is positive when every packet has payload",
            all_data,
            f["fwd_packet_length_min"] > 0,
        )
    )

    # A5: combined packet-length features pool both directions.
    both = has_fwd & (n_b > 0)
    rows.append(
        _row(
            "A5: packet_length_max is the larger directional maximum",
            both,
            f["packet_length_max"]
            == np.maximum(f["fwd_packet_length_max"], f["bwd_packet_length_max"]),
        )
    )
    rows.append(
        _row(
            "A5: packet_length_min is the smaller directional minimum",
            both,
            f["packet_length_min"]
            == np.minimum(f["fwd_packet_length_min"], f["bwd_packet_length_min"]),
        )
    )
    total = n_f + n_b
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled_mean = (bytes_f + bytes_b) / total
        squares = _sum_of_squares(
            n_f, f["fwd_packet_length_mean"], f["fwd_packet_length_std"]
        ) + _sum_of_squares(
            n_b, f["bwd_packet_length_mean"], f["bwd_packet_length_std"]
        )
        pooled_variance = (squares - total * pooled_mean**2) / (total - 1)
    rows.append(
        _row(
            "A5: packet_length_mean is total bytes / total packets",
            total > 0,
            _close(f["packet_length_mean"], pooled_mean, pooled_mean),
        )
    )
    rows.append(
        _row(
            "A5: packet_length_variance is the pooled sample variance",
            total > 1,
            _close(
                f["packet_length_variance"],
                pooled_variance,
                squares / np.maximum(total - 1, 1),
            ),
        )
    )

    # A6: subflow and segment-size features follow from the totals.
    for column, expected, checked in (
        ("subflow_fwd_packets", n_f, has_fwd),
        ("subflow_fwd_bytes", bytes_f, has_fwd),
        ("subflow_bwd_packets", n_b, n_b > 0),
        ("subflow_bwd_bytes", bytes_b, n_b > 0),
        ("fwd_segment_size_avg", f["fwd_packet_length_mean"], has_fwd),
        ("bwd_segment_size_avg", f["bwd_packet_length_mean"], n_b > 0),
    ):
        source = (
            "the direction's total"
            if column.startswith("subflow")
            else ("the direction's mean packet length")
        )
        rows.append(
            _row(
                f"A6: {column} equals {source}",
                checked,
                _close(f[column], expected, expected),
            )
        )

    # A12: total_tcp_flow_time is a span inside the flow, so dilation scales it.
    tcp = f["protocol"] == TCP
    rows.append(
        _row(
            "A12: TCP total_tcp_flow_time equals flow_duration",
            tcp,
            _close(f["total_tcp_flow_time"], f["flow_duration"], f["flow_duration"]),
        )
    )
    rows.append(
        _row(
            "A12: TCP total_tcp_flow_time is at most flow_duration",
            tcp,
            f["total_tcp_flow_time"] <= f["flow_duration"] * (1 + RTOL),
        )
    )
    rows.append(
        _row(
            "A12: non-TCP total_tcp_flow_time is 0", ~tcp, f["total_tcp_flow_time"] == 0
        )
    )

    # A11: every packet in a bulk carries payload, so bytes per bulk >= packets.
    for direction in ("fwd", "bwd"):
        bulk_bytes = f[f"{direction}_bytes_per_bulk_avg"]
        bulk_packets = f[f"{direction}_packet_per_bulk_avg"]
        in_bulk = bulk_packets > 0
        rows.append(
            _row(
                f"A11 {direction}: bytes per bulk at least packets per bulk",
                in_bulk,
                bulk_bytes >= bulk_packets,
            )
        )

    return pd.DataFrame(rows).set_index("check")


def exporter_facts(frame: pd.DataFrame) -> dict[str, float | int]:
    """A1, A7 and A8: values that reveal how the exporter measured flows."""
    tcp = (frame["protocol"] == TCP) & (frame["total_fwd_packet"] > 0)
    fwd_min = frame.loc[tcp, "fwd_packet_length_min"]
    idle = frame["idle_max"] > 0
    no_idle = ~idle & (frame["total_fwd_packet"] + frame["total_bwd_packets"] > 1)
    new_subflow = frame["subflow_fwd_packets"] != frame["total_fwd_packet"]
    any_bulk = (frame["fwd_packet_per_bulk_avg"] > 0) | (
        frame["bwd_packet_per_bulk_avg"] > 0
    )
    duration_s = frame["flow_duration"] / MICROSECONDS

    def smallest(series: pd.Series) -> float:
        return float(series.min()) if len(series) else float("nan")

    def largest(series: pd.Series) -> float:
        return float(series.max()) if len(series) else float("nan")

    return {
        # A1: payload lengths are 0 for packets without data; whole packets never are.
        "a1_tcp_flows": int(tcp.sum()),
        "a1_tcp_flows_with_zero_length_forward_packet": int((fwd_min == 0).sum()),
        "a1_smallest_positive_forward_length": smallest(fwd_min[fwd_min > 0]),
        # A7: the activity timeout separates active and idle periods.
        "a7_flows_with_idle_periods": int(idle.sum()),
        "a7_smallest_idle_min_s": smallest(frame.loc[idle, "idle_min"] / MICROSECONDS),
        "a7_multi_packet_flows_without_idle": int(no_idle.sum()),
        "a7_largest_gap_without_idle_s": largest(
            frame.loc[no_idle, "flow_iat_max"] / MICROSECONDS
        ),
        "a7_of_which_active_max_is_0": int(
            (frame.loc[no_idle, "active_max"] == 0).sum()
        ),
        "a7_flows_with_several_subflows": int(new_subflow.sum()),
        "a7_smallest_largest_gap_with_several_subflows_s": smallest(
            frame.loc[new_subflow, "flow_iat_max"] / MICROSECONDS
        ),
        "a7_largest_gap_with_one_subflow_s": largest(
            frame.loc[~new_subflow, "flow_iat_max"] / MICROSECONDS
        ),
        "a7_flows_with_bulks": int(any_bulk.sum()),
        # A8: the flow timeout bounds flow duration.
        "a8_longest_flow_s": float(duration_s.max()),
        "a8_flow_duration_99_9th_percentile_s": float(duration_s.quantile(0.999)),
    }


def _share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else float("nan")


def _common_values(values: pd.Series, n: int = 4) -> str:
    shares = values.round(3).value_counts(normalize=True).head(n)
    return ", ".join(f"{value:g} ({share:.1%})" for value, share in shares.items())


def diagnostics(frame: pd.DataFrame) -> dict[str, float | int | str]:
    """Measurements that explain how A3, A4, A6 and the bulk threshold behave.

    Hypotheses under test: ``fwd_act_data_pkts`` omits the flow's first packet,
    and subflow features divide the totals by a count of gaps above 1 second.
    """
    n_f = frame["total_fwd_packet"]
    bytes_f = frame["total_length_of_fwd_packet"]
    active = frame["fwd_act_data_pkts"]
    all_data = (n_f > 0) & (frame["fwd_packet_length_min"] > 0)
    no_active = (bytes_f > 0) & (active == 0)
    short_gaps = frame["flow_iat_max"] <= MICROSECONDS
    has_fwd = n_f > 0
    sub_packets = frame["subflow_fwd_packets"]
    nonzero = has_fwd & (sub_packets > 0)
    ratio = n_f[nonzero] / sub_packets[nonzero]
    bulk = (frame["fwd_packet_per_bulk_avg"] > 0) | (
        frame["bwd_packet_per_bulk_avg"] > 0
    )
    return {
        "a3_flows_where_every_forward_packet_has_payload": int(all_data.sum()),
        "a3_of_which_act_equals_packets": _share(active[all_data] == n_f[all_data]),
        "a3_of_which_act_equals_packets_minus_1": _share(
            active[all_data] == n_f[all_data] - 1
        ),
        "a3_forward_packets_minus_act_where_all_have_payload": _common_values(
            n_f[all_data] - active[all_data]
        ),
        "a3_flows_with_forward_bytes_but_act_0": int(no_active.sum()),
        "a3_of_which_bytes_equal_forward_max": _share(
            bytes_f[no_active] == frame.loc[no_active, "fwd_packet_length_max"]
        ),
        "a3_of_which_one_forward_packet": _share(n_f[no_active] == 1),
        "a3_flows_with_act_but_no_forward_bytes": int(
            ((active > 0) & (bytes_f == 0)).sum()
        ),
        "a6_share_subflow_fwd_packets_0": _share(sub_packets[has_fwd] == 0),
        "a6_share_0_when_no_gap_above_1s": _share(
            sub_packets[has_fwd & short_gaps] == 0
        ),
        "a6_share_0_when_a_gap_above_1s": _share(
            sub_packets[has_fwd & ~short_gaps] == 0
        ),
        "a6_packets_per_subflow_packet_common_values": _common_values(ratio),
        "a6_share_ratio_is_whole_number": _share(np.isclose(ratio, np.round(ratio))),
        "a7_flows_with_bulks_and_no_gap_below_1s": int(
            (bulk & (frame["flow_iat_min"] > MICROSECONDS)).sum()
        ),
        "a7_largest_smallest_gap_in_flows_with_bulks_s": float(
            frame.loc[bulk, "flow_iat_min"].max() / MICROSECONDS
        )
        if bulk.any()
        else float("nan"),
    }


def subflow_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Flows with zero and non-zero subflow features, compared on simple traits.

    Shares are of flows in each column. Used to find what makes the exporter
    report subflows, which decides whether time dilation can change them.
    """
    has_fwd = frame["total_fwd_packet"] > 0
    flows = frame[has_fwd]
    nonzero = flows["subflow_fwd_packets"] > 0
    packets = flows["total_fwd_packet"] + flows["total_bwd_packets"]
    multi = packets >= 2
    traits = {
        "flows": None,
        "lasting at least 119 s": flows["flow_duration"] >= 119 * MICROSECONDS,
        "with an idle period": flows["idle_max"] > 0,
        "with a gap above 1 s": flows["flow_iat_max"] > MICROSECONDS,
        "with every gap above 1 s": multi & (flows["flow_iat_min"] > MICROSECONDS),
        "TCP": flows["protocol"] == TCP,
        "with a FIN": flows["fin_flag_count"] > 0,
        "with a RST": flows["rst_flag_count"] > 0,
        "with forward bulks": flows["fwd_packet_per_bulk_avg"] > 0,
        "attacks": flows["is_attack"],
        "with subflow_fwd_packets equal to 1": flows["subflow_fwd_packets"] == 1,
        "median packets": packets,
        "median duration (s)": flows["flow_duration"] / MICROSECONDS,
    }
    rows = {}
    for name, values in traits.items():
        row = {}
        for column, mask in (("subflows_0", ~nonzero), ("subflows_non_zero", nonzero)):
            if values is None:
                row[column] = int(mask.sum())
            elif name.startswith("median"):
                row[column] = (
                    float(values[mask].median()) if mask.any() else float("nan")
                )
            else:
                row[column] = _share(values[mask])
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index").astype(object)
    table.loc["flows"] = table.loc["flows"].map(int)
    table.index.name = "trait"
    return table


def _top(values: pd.Series, n: int = 3) -> str:
    shares = values.value_counts(normalize=True).head(n)
    return ", ".join(f"{value} ({share:.1%})" for value, share in shares.items())


def family_table(frame: pd.DataFrame) -> pd.DataFrame:
    """A9 and A10 per evaluated attack family, plus perturbation reach."""
    rows = {}
    for family in EVALUATED_FAMILIES:
        flows = frame[(frame["family"] == family) & frame["is_attack"]]
        if flows.empty:
            continue
        packets = flows["total_fwd_packet"] + flows["total_bwd_packets"]
        rows[family] = {
            "flows": len(flows),
            "top_sources": _top(flows["src_ip"]),
            "top_destinations": _top(flows["dst_ip"]),
            "largest_forward_payload": float(flows["fwd_packet_length_max"].max()),
            "share_above_1460": float(
                (flows["fwd_packet_length_max"] > ETHERNET_SEGMENT_PAYLOAD).mean()
            ),
            "share_with_forward_payload": float(
                (flows["fwd_act_data_pkts"] > 0).mean()
            ),
            "share_with_two_or_more_packets": float((packets >= 2).mean()),
            "median_largest_gap_s": float(
                flows["flow_iat_max"].median() / MICROSECONDS
            ),
            "longest_flow_s": float(flows["flow_duration"].max() / MICROSECONDS),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "family"
    return table


def run_checks(frame: pd.DataFrame) -> AssumptionReport:
    """``frame`` needs the flow features, ``protocol``, addresses and targets."""
    return AssumptionReport(
        checks=consistency_checks(frame),
        facts=exporter_facts(frame),
        tables={"families": family_table(frame), "subflows": subflow_profile(frame)},
        diagnostics=diagnostics(frame),
    )


def render_markdown(report: AssumptionReport, source_sha256: str) -> str:
    # Object dtype keeps counts as integers next to the float measurements.
    facts = pd.Series(report.facts, dtype=object).to_frame("value")
    lines = [
        "# Threat-model assumptions about the flow exporter",
        "",
        "Generated by `robustnids adversarial check-assumptions`. Do not edit by hand.",
        "Assumption IDs refer to section 9 of docs/THREAT_MODEL.md.",
        "",
        f"- Source SHA-256: `{source_sha256}`",
        "",
        "## Consistency checks (A2-A6, A11, A12)",
        "",
        "Rows where the relationship holds, up to floating-point rounding. Rows are "
        "checked only where the relationship is defined.",
        "",
        markdown_table(report.checks),
        "",
        "## Exporter facts (A1, A7, A8)",
        "",
        "Durations in seconds. A1: payload-based lengths give TCP flows zero-length "
        "packets; whole-packet lengths would not. A7: a gap longer than a threshold "
        "starts an idle period or a new subflow, so each threshold lies between the "
        "largest gap in flows that never crossed it and the smallest gap (or idle "
        "period) in flows that did. A8: the longest flow bounds the flow timeout "
        "from below.",
        "",
        markdown_table(facts),
        "",
        "## Diagnostics (A3, A4, A6, A7)",
        "",
        "Tests of two explanations: `fwd_act_data_pkts` leaves out the flow's first "
        "packet, and subflow features divide the totals by a count of gaps longer "
        "than 1 second. Shares are of the flows named in each row; common values "
        "list the most frequent values with their share.",
        "",
        markdown_table(pd.Series(report.diagnostics, dtype=object).to_frame("value")),
        "",
        "## Subflow profile (A6)",
        "",
        "Flows with forward packets, split by whether the exporter reported "
        "subflows. Shares are of the flows in each column.",
        "",
        markdown_table(report.tables["subflows"]),
        "",
        "## Attack families (A9, A10)",
        "",
        "Effective attack flows only (Attempted flows excluded). Sources and "
        "destinations are the most frequent addresses with their share of flows. "
        "Payload sizes in bytes.",
        "",
        markdown_table(report.tables["families"]),
    ]
    return "\n".join(lines) + "\n"


def write_report(
    report: AssumptionReport, source_sha256: str, report_dir: Path
) -> None:
    tables_dir = report_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    report.checks.to_csv(tables_dir / "checks.csv", lineterminator="\n")
    for name, table in report.tables.items():
        table.to_csv(tables_dir / f"{name}.csv", lineterminator="\n")
    (report_dir / "facts.json").write_text(
        json.dumps({**report.facts, **report.diagnostics}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (report_dir / "report.md").write_text(
        render_markdown(report, source_sha256), encoding="utf-8", newline="\n"
    )
