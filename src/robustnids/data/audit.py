"""Data quality audit of the ingested CIC-IDS2017 flows.

Every number in the generated report comes from these functions. The report
states what each table measures but draws no conclusions; interpretation is
written separately, after the figures have been reviewed.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data import cicids2017 as schema

logger = logging.getLogger(__name__)

BENIGN_LABEL = "BENIGN"
NO_ATTEMPT_CATEGORY = -1


@dataclass
class AuditReport:
    facts: dict[str, int | float | str] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


def row_hashes(frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> np.ndarray:
    """64-bit hash per row over ``columns``; equal rows always hash equally."""
    return pd.util.hash_pandas_object(frame[list(columns)], index=False).to_numpy()


def label_counts(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(
        frame[schema.LABEL_COLUMN],
        frame["day"],
        margins=True,
        margins_name="total",
        dropna=False,
    )


def attempted_breakdown(frame: pd.DataFrame) -> pd.DataFrame:
    attempted = frame[frame[schema.ATTEMPTED_COLUMN] != NO_ATTEMPT_CATEGORY]
    return pd.crosstab(
        attempted[schema.LABEL_COLUMN], attempted[schema.ATTEMPTED_COLUMN]
    )


def timestamp_ranges(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("day", observed=True)["timestamp"].agg(["min", "max"])


def value_problems(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing, infinite and negative values per flow feature (non-zero rows only)."""
    rows = {}
    for column in schema.FLOW_FEATURE_COLUMNS:
        values = frame[column].to_numpy()
        counts = {
            "missing": int(np.isnan(values).sum()),
            "positive_infinity": int(np.isposinf(values).sum()),
            "negative_infinity": int(np.isneginf(values).sum()),
            "negative_finite": int((np.isfinite(values) & (values < 0)).sum()),
        }
        if any(counts.values()):
            rows[column] = counts
    return pd.DataFrame.from_dict(rows, orient="index", dtype="int64")


def constant_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Flow features holding one value across all rows, with that value."""
    constants = {
        column: frame[column].iloc[0]
        for column in schema.FLOW_FEATURE_COLUMNS
        if frame[column].nunique(dropna=False) <= 1
    }
    table = pd.DataFrame.from_dict(constants, orient="index", columns=["value"])
    table.index.name = "feature"
    return table


def duplicate_analysis(
    frame: pd.DataFrame,
) -> tuple[dict[str, int], pd.DataFrame, pd.DataFrame]:
    """Duplicates of the flow-feature vector, with and without label conflicts.

    A *repeated* row is any occurrence of a feature vector after its first.
    A *conflicting* group is a feature vector that appears under more than one
    label, which no classifier using these features can separate.

    Returns summary facts, repeats per label, and the label combinations found
    in conflicting groups.
    """
    hashes = row_hashes(frame, schema.FLOW_FEATURE_COLUMNS)
    labels = frame[schema.LABEL_COLUMN].to_numpy()
    is_attack = labels != BENIGN_LABEL
    keyed = pd.DataFrame({"hash": hashes, "label": labels, "is_attack": is_attack})

    in_group = keyed["hash"].duplicated(keep=False)
    by_hash = keyed.groupby("hash")
    label_conflict = by_hash["label"].nunique() > 1
    binary_conflict = by_hash["is_attack"].nunique() > 1
    conflicting_hashes = label_conflict[label_conflict].index
    binary_conflicting_hashes = binary_conflict[binary_conflict].index

    facts = {
        "rows": len(frame),
        "distinct_feature_vectors": int(keyed["hash"].nunique()),
        "repeated_rows": int(keyed["hash"].duplicated(keep="first").sum()),
        "duplicate_groups": int(keyed.loc[in_group, "hash"].nunique()),
        "groups_with_conflicting_labels": len(conflicting_hashes),
        "rows_in_conflicting_groups": int(keyed["hash"].isin(conflicting_hashes).sum()),
        "groups_mixing_benign_and_non_benign": len(binary_conflicting_hashes),
        "rows_mixing_benign_and_non_benign": int(
            keyed["hash"].isin(binary_conflicting_hashes).sum()
        ),
    }

    repeated_within_label = keyed.duplicated(subset=["label", "hash"], keep="first")
    per_label = (
        keyed.assign(repeated=repeated_within_label)
        .groupby("label")["repeated"]
        .agg(rows="size", repeated_within_label="sum")
    )
    per_label["repeated_share"] = per_label["repeated_within_label"] / per_label["rows"]

    conflicting = keyed[keyed["hash"].isin(conflicting_hashes)].groupby("hash")
    conflicts = (
        pd.DataFrame(
            {
                "labels": conflicting["label"].agg(
                    lambda s: " | ".join(sorted(set(s)))
                ),
                "rows": conflicting.size(),
            }
        )
        .groupby("labels")["rows"]
        .agg(groups="size", rows="sum")
        .sort_values("rows", ascending=False)
    )
    return facts, per_label.sort_values("rows", ascending=False), conflicts


# Exact relationships the flow exporter should satisfy. Durations are in
# microseconds. Each entry: observed column, expected value, rows where defined.
_Identity = tuple[
    str, Callable[[pd.DataFrame], pd.Series], Callable[[pd.DataFrame], pd.Series]
]


def _seconds(f: pd.DataFrame) -> pd.Series:
    return f["flow_duration"] / 1e6


def _total_bytes(f: pd.DataFrame) -> pd.Series:
    return f["total_length_of_fwd_packet"] + f["total_length_of_bwd_packet"]


def _total_packets(f: pd.DataFrame) -> pd.Series:
    return f["total_fwd_packet"] + f["total_bwd_packets"]


IDENTITIES: dict[str, _Identity] = {
    "flow_bytes_per_s = total bytes / duration": (
        "flow_bytes_per_s",
        lambda f: _total_bytes(f) / _seconds(f),
        lambda f: f["flow_duration"] > 0,
    ),
    "flow_packets_per_s = total packets / duration": (
        "flow_packets_per_s",
        lambda f: _total_packets(f) / _seconds(f),
        lambda f: f["flow_duration"] > 0,
    ),
    "fwd_packets_per_s = forward packets / duration": (
        "fwd_packets_per_s",
        lambda f: f["total_fwd_packet"] / _seconds(f),
        lambda f: f["flow_duration"] > 0,
    ),
    "bwd_packets_per_s = backward packets / duration": (
        "bwd_packets_per_s",
        lambda f: f["total_bwd_packets"] / _seconds(f),
        lambda f: f["flow_duration"] > 0,
    ),
    "average_packet_size = total bytes / total packets": (
        "average_packet_size",
        lambda f: _total_bytes(f) / _total_packets(f),
        lambda f: _total_packets(f) > 0,
    ),
    "fwd_packet_length_mean = forward bytes / forward packets": (
        "fwd_packet_length_mean",
        lambda f: f["total_length_of_fwd_packet"] / f["total_fwd_packet"],
        lambda f: f["total_fwd_packet"] > 0,
    ),
    "flow_iat_mean = duration / (packets - 1)": (
        "flow_iat_mean",
        lambda f: f["flow_duration"] / (_total_packets(f) - 1),
        lambda f: _total_packets(f) > 1,
    ),
    "packet_length_variance = packet_length_std squared": (
        "packet_length_variance",
        lambda f: f["packet_length_std"] ** 2,
        lambda f: pd.Series(True, index=f.index),
    ),
}


def identity_checks(
    frame: pd.DataFrame, rtol: float = 1e-6, atol: float = 1e-6
) -> pd.DataFrame:
    rows = {}
    for name, (column, expected_fn, defined_fn) in IDENTITIES.items():
        observed = frame[column].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = expected_fn(frame).to_numpy()
        checked = defined_fn(frame).to_numpy() & np.isfinite(observed)
        checked &= np.isfinite(expected)
        holds = np.isclose(observed[checked], expected[checked], rtol=rtol, atol=atol)
        rows[name] = {
            "rows_checked": int(checked.sum()),
            "rows_holding": int(holds.sum()),
            "share_holding": float(holds.mean()) if holds.size else float("nan"),
            "rows_not_applicable": int((~checked).sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def stratified_random_split(
    labels: np.ndarray, test_fraction: float, seed: int
) -> np.ndarray:
    """Boolean test mask from a per-label random split (the conventional protocol)."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(labels), dtype=bool)
    codes, _ = pd.factorize(labels, sort=True)
    for code in np.unique(codes):
        members = np.flatnonzero(codes == code)
        n_test = round(len(members) * test_fraction)
        is_test[rng.choice(members, size=n_test, replace=False)] = True
    return is_test


def random_split_overlap(
    frame: pd.DataFrame, test_fraction: float = 0.2, seed: int = 42
) -> pd.DataFrame:
    """Share of test flows whose key also occurs in training under a random split.

    Keys, from most to least specific: the full flow-feature vector, the
    exporter's Flow ID, the conversation (source, destination, destination
    port, protocol) and the host pair (source, destination).
    """
    keys = {
        "identical_feature_vector": row_hashes(frame, schema.FLOW_FEATURE_COLUMNS),
        "same_flow_id": row_hashes(frame, ["flow_id"]),
        "same_conversation": row_hashes(
            frame, ["src_ip", "dst_ip", "dst_port", "protocol"]
        ),
        "same_host_pair": row_hashes(frame, ["src_ip", "dst_ip"]),
    }
    labels = frame[schema.LABEL_COLUMN].to_numpy()
    is_test = stratified_random_split(labels, test_fraction, seed)
    is_attack = labels != BENIGN_LABEL

    rows = {}
    for name, key in keys.items():
        seen_in_train = np.isin(key[is_test], key[~is_test])
        attack_in_test = is_attack[is_test]
        rows[name] = {
            "all_test_flows": float(seen_in_train.mean()),
            "non_benign_test_flows": float(seen_in_train[attack_in_test].mean())
            if attack_in_test.any()
            else float("nan"),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def run_audit(frame: pd.DataFrame, seed: int = 42) -> AuditReport:
    report = AuditReport()
    logger.info("Counting labels")
    report.tables["label_counts"] = label_counts(frame)
    report.tables["attempted_breakdown"] = attempted_breakdown(frame)
    report.tables["timestamp_ranges"] = timestamp_ranges(frame)
    logger.info("Checking for missing, infinite and negative values")
    report.tables["value_problems"] = value_problems(frame)
    report.tables["constant_features"] = constant_features(frame)
    logger.info("Analysing duplicates")
    duplicate_facts, per_label, conflicts = duplicate_analysis(frame)
    report.facts.update(duplicate_facts)
    report.tables["duplicates_per_label"] = per_label
    report.tables["label_conflicts"] = conflicts
    logger.info("Checking derived-feature identities")
    report.tables["identity_checks"] = identity_checks(frame)
    logger.info("Measuring overlap under a random split")
    report.tables["random_split_overlap"] = random_split_overlap(frame, seed=seed)
    report.facts["random_split_seed"] = seed
    report.facts["flow_feature_columns"] = len(schema.FLOW_FEATURE_COLUMNS)
    return report


def _format(value: object) -> str:
    if isinstance(value, bool | np.bool_):
        return str(value)
    if isinstance(value, int | np.integer):
        return f"{value:,}"
    if isinstance(value, float | np.floating):
        return "n/a" if np.isnan(value) else f"{value:.4f}"
    return str(value)


def markdown_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "_None._"
    index_name = table.index.name or ""
    header = [index_name, *map(str, table.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    # itertuples keeps each column's type; iterrows would turn integer counts
    # into floats whenever a row also holds a float.
    for index, *values in table.itertuples(index=True, name=None):
        cells = [_format(index), *(_format(value) for value in values)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


_SECTIONS = (
    ("label_counts", "Labels per capture day", "Flow counts per label and day."),
    (
        "attempted_breakdown",
        "Attempted flows",
        "Flows with an Attempted Category other than -1, by label and category.",
    ),
    (
        "timestamp_ranges",
        "Timestamp ranges",
        "First and last flow timestamp per day, as stored in the source files.",
    ),
    (
        "value_problems",
        "Missing, infinite and negative values",
        "Counts per flow feature; features with no such values are omitted.",
    ),
    (
        "constant_features",
        "Constant features",
        "Flow features with a single value across the whole dataset.",
    ),
    (
        "duplicates_per_label",
        "Duplicates per label",
        "Rows repeating an earlier flow-feature vector with the same label.",
    ),
    (
        "label_conflicts",
        "Label conflicts",
        "Label combinations sharing an identical flow-feature vector: the number "
        "of distinct vectors (groups) and the rows they cover.",
    ),
    (
        "identity_checks",
        "Derived-feature identities",
        "Rows where a derived feature equals its definition from other features "
        "(relative tolerance 1e-6). Rows are not applicable where the definition "
        "is undefined (for example zero duration) or a value is not finite.",
    ),
    (
        "random_split_overlap",
        "Overlap under a stratified random 80/20 split",
        "Share of test flows whose key also appears in the training partition.",
    ),
)


def render_markdown(report: AuditReport, ingest_summary: dict) -> str:
    lines = [
        f"# Data quality audit: {ingest_summary['dataset']}",
        "",
        "Generated by `robustnids data audit`. Do not edit by hand.",
        "",
        f"- Source file: `{ingest_summary['source_file']}`",
        f"- Source SHA-256: `{ingest_summary['source_sha256']}`",
        "",
        "## Summary",
        "",
        "Duplicates are computed over the flow-feature vector only, excluding "
        "identifiers, timestamps and labels. Non-benign means any label other "
        "than BENIGN, including Attempted labels.",
        "",
        markdown_table(
            pd.DataFrame.from_dict(report.facts, orient="index", columns=["value"])
        ),
    ]
    for key, title, description in _SECTIONS:
        lines += [
            "",
            f"## {title}",
            "",
            description,
            "",
            markdown_table(report.tables[key]),
        ]
    return "\n".join(lines) + "\n"


def write_report(report: AuditReport, ingest_summary: dict, report_dir: Path) -> None:
    tables_dir = report_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in report.tables.items():
        table.to_csv(tables_dir / f"{name}.csv", lineterminator="\n")
    (report_dir / "facts.json").write_text(
        json.dumps(report.facts, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (report_dir / "report.md").write_text(
        render_markdown(report, ingest_summary), encoding="utf-8", newline="\n"
    )
