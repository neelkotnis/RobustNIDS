"""Data quality audit of the ingested UNSW-NB15 records (docs/UNSW_NB15.md).

Measures what the replication plan leaves to the data: the raw label
spellings, the two capture runs, duplicates and label conflicts, how well the
TTL features alone separate attacks from normal traffic, and the identities
between features that an exact evasion attack would need. As for CIC-IDS2017,
the report states what each table measures and draws no conclusions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data import unsw_nb15 as schema
from robustnids.data.audit import AuditReport, markdown_table, row_hashes

logger = logging.getLogger(__name__)

# A gap longer than this between consecutive start times separates two runs.
RUN_GAP_SECONDS = 6 * 3600
QUANTILES = (0.01, 0.5, 0.99)


def capture_runs(stime: pd.Series, gap_seconds: int = RUN_GAP_SECONDS) -> pd.Series:
    """Run number (1, 2, ...) per record, from gaps in the start times."""
    order = np.sort(stime.dropna().unique())
    starts = order[1:][np.diff(order) > gap_seconds]
    return pd.Series(
        np.searchsorted(starts, stime.to_numpy(), side="right") + 1,
        index=stime.index,
        dtype="int8",
    )


def run_table(frame: pd.DataFrame, runs: pd.Series) -> pd.DataFrame:
    grouped = frame.assign(run=runs).groupby("run")
    table = pd.DataFrame(
        {
            "first_start_utc": pd.to_datetime(grouped["stime"].min(), unit="s"),
            "last_start_utc": pd.to_datetime(grouped["stime"].max(), unit="s"),
            "records": grouped.size(),
            "attacks": grouped["label"].sum(),
        }
    )
    table["hours"] = (
        table["last_start_utc"] - table["first_start_utc"]
    ).dt.total_seconds() / 3600
    table.index.name = "run"
    return table


def raw_categories(frame: pd.DataFrame, runs: pd.Series) -> pd.DataFrame:
    """Every attack_cat value as written (quoted, to show spaces), by label and run."""
    values = frame["attack_cat"].map(repr)
    table = pd.crosstab(values, [frame["label"], runs], dropna=False)
    table.columns = [f"label {label}, run {run}" for label, run in table.columns]
    table["total"] = table.sum(axis=1)
    table.index.name = "attack_cat (as written)"
    return table.sort_values("total", ascending=False)


def files_and_runs(frame: pd.DataFrame, runs: pd.Series) -> pd.DataFrame:
    """Records per source file and capture run."""
    table = pd.crosstab(frame["source_file"], runs)
    table.columns = [f"run {run}" for run in table.columns]
    table.index.name = "file"
    return table


def missing_by_group(frame: pd.DataFrame, runs: pd.Series) -> pd.DataFrame:
    """Share of missing values per numeric feature, by run and label.

    Shows whether blanks mean "not applicable" for every kind of record, or
    follow the run or the label, in which case they would be a shortcut.
    """
    columns = [c for c in schema.NUMERIC_FEATURE_COLUMNS if frame[c].isna().any()]
    groups = pd.MultiIndex.from_arrays([runs, frame["label"]], names=["run", "label"])
    table = frame[columns].isna().groupby(groups).mean().T
    table.columns = [f"run {run}, label {label}" for run, label in table.columns]
    table.index.name = "feature"
    return table


def value_problems(frame: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for column in schema.NUMERIC_FEATURE_COLUMNS:
        values = frame[column].to_numpy(dtype="float64")
        counts = {
            "missing": int(np.isnan(values).sum()),
            "negative": int((values < 0).sum()),
        }
        if any(counts.values()):
            rows[column] = counts
    table = pd.DataFrame.from_dict(rows, orient="index", dtype="int64")
    table.index.name = "feature"
    return table


def duplicate_analysis(frame: pd.DataFrame) -> tuple[dict[str, int], pd.DataFrame]:
    """Repeated flow-feature vectors, and vectors that carry both labels.

    A repeated record is any occurrence of a feature vector after its first. A
    conflicting vector appears both as normal traffic and as an attack.
    """
    hashes = pd.Series(row_hashes(frame, schema.FLOW_FEATURE_COLUMNS))
    full = pd.Series(row_hashes(frame, schema.COLUMNS))
    repeated = hashes.duplicated()
    labels = frame["label"].to_numpy()
    per_vector = pd.DataFrame({"hash": hashes, "label": labels}).groupby("hash")
    conflicting = per_vector["label"].nunique() > 1
    in_conflict = hashes.isin(conflicting[conflicting].index)

    facts = {
        "records": len(frame),
        "repeated_feature_vectors": int(repeated.sum()),
        "repeated_full_records": int(full.duplicated().sum()),
        "conflicting_vectors": int(conflicting.sum()),
        "records_in_conflicting_vectors": int(in_conflict.sum()),
    }
    per_label = (
        pd.DataFrame(
            {
                "records": pd.Series(labels).value_counts().sort_index(),
                "repeated": pd.Series(labels[repeated.to_numpy()]).value_counts(),
            }
        )
        .fillna(0)
        .astype("int64")
    )
    per_label["repeated_share"] = per_label["repeated"] / per_label["records"]
    per_label.index.name = "label"
    return facts, per_label


def one_rule(frame: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, float]:
    """Accuracy of predicting the majority label for each value of ``columns``.

    Descriptive only: the rule is fitted and scored on all records, which
    shows how much the values alone separate the labels, not how a model
    would generalise.
    """
    counts = frame.groupby(list(columns), dropna=False)["label"].agg(["sum", "count"])
    correct = np.maximum(counts["sum"], counts["count"] - counts["sum"]).sum()
    attacks = frame["label"].sum()
    return {
        "distinct_values": len(counts),
        "accuracy": correct / len(frame),
        "majority_class_accuracy": max(attacks, len(frame) - attacks) / len(frame),
    }


def ttl_separability(frame: pd.DataFrame) -> pd.DataFrame:
    rules = {column: (column,) for column in schema.TTL_COLUMNS}
    rules["sttl + dttl"] = ("sttl", "dttl")
    table = pd.DataFrame(
        {name: one_rule(frame, cols) for name, cols in rules.items()}
    ).T
    table["distinct_values"] = table["distinct_values"].astype("int64")
    table.index.name = "rule on"
    return table


def ttl_values(
    frame: pd.DataFrame, column: str = "sttl", top: int = 15
) -> pd.DataFrame:
    """The most frequent values of a TTL feature with their attack share."""
    grouped = frame.groupby(column)["label"].agg(["count", "sum"])
    grouped.columns = ["records", "attacks"]
    grouped["attack_share"] = grouped["attacks"] / grouped["records"]
    grouped.index.name = column
    return grouped.sort_values("records", ascending=False).head(top)


def attack_sources(frame: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Source addresses sending the most attack records, with their normal records."""
    grouped = frame.groupby("srcip")["label"].agg(["sum", "count"])
    grouped.columns = ["attacks", "records"]
    grouped["normal"] = grouped["records"] - grouped["attacks"]
    grouped.index.name = "srcip"
    return grouped.sort_values("attacks", ascending=False).head(top)


def _relation(
    lhs: pd.Series,
    rhs: pd.Series,
    applicable: pd.Series,
    *,
    rel: float,
    absolute: float,
) -> dict[str, float]:
    lhs, rhs = lhs[applicable].to_numpy(float), rhs[applicable].to_numpy(float)
    finite = np.isfinite(lhs) & np.isfinite(rhs)
    lhs, rhs = lhs[finite], rhs[finite]
    holds = np.isclose(lhs, rhs, rtol=rel, atol=absolute)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = lhs / rhs
    ratio = ratio[np.isfinite(ratio)]
    result = {
        "applicable": int(finite.sum()),
        "holds": int(holds.sum()),
        "share": float(holds.mean()) if len(holds) else float("nan"),
    }
    for q in QUANTILES:
        result[f"ratio_q{q:g}"] = float(np.quantile(ratio, q)) if len(ratio) else np.nan
    return result


def identity_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """How often candidate formulas between features hold (docs/UNSW_NB15.md, 5).

    For each relation *left = right*: the records where it is defined, the
    share where it holds within the stated tolerance, and quantiles of
    left / right, which reveal a constant factor or unit if the formula is
    right up to one.
    """
    f = frame
    positive_dur = f["dur"] > 0
    tcp = f["proto"].str.strip().str.lower() == "tcp"
    relations = {
        "sload = 8 * sbytes / dur": (
            f["sload"],
            8 * f["sbytes"] / f["dur"],
            positive_dur,
            1e-3,
            0.0,
        ),
        "dload = 8 * dbytes / dur": (
            f["dload"],
            8 * f["dbytes"] / f["dur"],
            positive_dur,
            1e-3,
            0.0,
        ),
        "sload = 8 * sbytes * (spkts - 1) / (spkts * dur)": (
            f["sload"],
            8 * f["sbytes"] * (f["spkts"] - 1) / (f["spkts"] * f["dur"]),
            positive_dur & (f["spkts"] > 0),
            1e-3,
            1e-6,
        ),
        "dload = 8 * dbytes * (dpkts - 1) / (dpkts * dur)": (
            f["dload"],
            8 * f["dbytes"] * (f["dpkts"] - 1) / (f["dpkts"] * f["dur"]),
            positive_dur & (f["dpkts"] > 0),
            1e-3,
            1e-6,
        ),
        "smeansz = sbytes / spkts": (
            f["smeansz"],
            f["sbytes"] / f["spkts"],
            f["spkts"] > 0,
            0.0,
            1.0,
        ),
        "dmeansz = dbytes / dpkts": (
            f["dmeansz"],
            f["dbytes"] / f["dpkts"],
            f["dpkts"] > 0,
            0.0,
            1.0,
        ),
        "ltime - stime = dur (within 1 s)": (
            f["ltime"] - f["stime"],
            f["dur"],
            f["dur"].notna(),
            0.0,
            1.0,
        ),
        "tcprtt = synack + ackdat (TCP)": (
            f["tcprtt"],
            f["synack"] + f["ackdat"],
            tcp,
            1e-6,
            1e-9,
        ),
        "sintpkt * (spkts - 1) = 1000 * dur": (
            f["sintpkt"] * (f["spkts"] - 1),
            1000 * f["dur"],
            f["spkts"] > 1,
            1e-3,
            1e-6,
        ),
        "dintpkt * (dpkts - 1) = 1000 * dur": (
            f["dintpkt"] * (f["dpkts"] - 1),
            1000 * f["dur"],
            f["dpkts"] > 1,
            1e-3,
            1e-6,
        ),
    }
    table = pd.DataFrame(
        {
            name: _relation(lhs, rhs, applicable, rel=rel, absolute=absolute)
            for name, (lhs, rhs, applicable, rel, absolute) in relations.items()
        }
    ).T
    for column in ("applicable", "holds"):
        table[column] = table[column].astype("int64")
    table.index.name = "relation"
    return table


def run_audit(frame: pd.DataFrame) -> AuditReport:
    report = AuditReport()
    runs = capture_runs(frame["stime"])
    report.facts["records"] = len(frame)
    report.facts["attack_records"] = int(frame["label"].sum())
    report.facts["capture_runs"] = int(runs.nunique())
    report.facts["distinct_attack_cat_values"] = int(
        frame["attack_cat"].nunique(dropna=False)
    )
    logger.info("Counting runs and labels")
    report.tables["runs"] = run_table(frame, runs)
    report.tables["files_and_runs"] = files_and_runs(frame, runs)
    report.tables["raw_categories"] = raw_categories(frame, runs)
    report.tables["value_problems"] = value_problems(frame)
    report.tables["missing_by_group"] = missing_by_group(frame, runs)
    logger.info("Analysing duplicates")
    duplicate_facts, per_label = duplicate_analysis(frame)
    report.facts.update(duplicate_facts)
    report.tables["duplicates_per_label"] = per_label
    logger.info("Measuring TTL separability")
    report.tables["ttl_separability"] = ttl_separability(frame)
    report.tables["sttl_values"] = ttl_values(frame, "sttl")
    report.tables["attack_sources"] = attack_sources(frame)
    logger.info("Checking feature identities")
    report.tables["identity_checks"] = identity_checks(frame)
    report.facts["flow_feature_columns"] = len(schema.FLOW_FEATURE_COLUMNS)
    return report


_SECTIONS = (
    (
        "runs",
        "Capture runs",
        "Records grouped into runs wherever consecutive start times are more than "
        f"{RUN_GAP_SECONDS // 3600} hours apart. Times are UTC.",
    ),
    (
        "files_and_runs",
        "Source files and runs",
        "Records per source file in each capture run.",
    ),
    (
        "raw_categories",
        "Attack categories as written",
        "Every value of `attack_cat` exactly as stored (quoted, so spaces show), "
        "by binary label and run.",
    ),
    (
        "conversion_problems",
        "Values that did not convert",
        "From ingestion: blank values, and values that could not be read as "
        "numbers (or as ports, which may be decimal or hexadecimal). Columns "
        "without either are omitted.",
    ),
    (
        "value_problems",
        "Missing and negative values",
        "Per numeric flow feature after conversion; features with neither are omitted.",
    ),
    (
        "missing_by_group",
        "Where values are missing",
        "Share of records with a missing value, per feature, by run and label.",
    ),
    (
        "duplicates_per_label",
        "Repeated feature vectors per label",
        "Records repeating an earlier flow-feature vector (all features except "
        "addresses, ports, times and labels).",
    ),
    (
        "ttl_separability",
        "TTL features alone",
        "Accuracy of predicting, for each value of the feature, the label most "
        "records with that value have, fitted and scored on all records; "
        "against always predicting the majority label.",
    ),
    (
        "sttl_values",
        "Most frequent source TTL values",
        "Records and attack share for the 15 most frequent values of `sttl`.",
    ),
    (
        "attack_sources",
        "Source addresses of attacks",
        "The 10 source addresses with the most attack records.",
    ),
    (
        "identity_checks",
        "Candidate feature identities",
        "For each relation: records where it is defined, the share where it holds "
        "within its tolerance, and quantiles of left / right.",
    ),
)


def _conversion_table(ingest_summary: dict) -> pd.DataFrame:
    rows = {
        column: {
            "blank": entry["blank"],
            "unparseable": entry["unparseable"],
            "examples": ", ".join(repr(v) for v in entry["examples"]),
        }
        for column, entry in ingest_summary["conversion_problems"].items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "column"
    return table


def render_markdown(report: AuditReport, ingest_summary: dict) -> str:
    tables = {**report.tables, "conversion_problems": _conversion_table(ingest_summary)}
    lines = [
        f"# Data quality audit: {ingest_summary['dataset']}",
        "",
        "Generated by `robustnids data audit --dataset unsw_nb15`. Do not edit by "
        "hand.",
        "",
        f"- Source fingerprint (SHA-256 of every file's path and hash): "
        f"`{ingest_summary['source_sha256']}`",
        "",
        "## Summary",
        "",
        markdown_table(
            pd.DataFrame.from_dict(report.facts, orient="index", columns=["value"])
        ),
    ]
    for key, title, description in _SECTIONS:
        lines += ["", f"## {title}", "", description, "", markdown_table(tables[key])]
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
