"""Schema and ingestion of UNSW-NB15 (Moustafa and Slay, MilCIS 2015).

The four full CSV files, ``UNSW-NB15_1.csv`` to ``UNSW-NB15_4.csv``, have no
header row; their column names come from the features file, which the official
folder names ``NUSW-NB15_features.csv``. Ingestion
checks those names against the schema below, so a different release fails
loudly rather than being read with shifted columns.

As for CIC-IDS2017, ingestion only changes representation. Every value is read
as text and converted explicitly: ports may be written in hexadecimal, and
some numeric columns contain blanks. Nothing is dropped or cleaned; every value
that could not be converted is counted in the ingest summary, and labels are
kept exactly as written so that the audit can show their raw spellings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids import provenance

logger = logging.getLogger(__name__)

DATASET_NAME = "unsw_nb15"
SUMMARY_FILENAME = "ingest_summary.json"

DATA_FILES: tuple[str, ...] = tuple(f"UNSW-NB15_{n}.csv" for n in range(1, 5))
# The official folder spells this file "NUSW-NB15_features.csv"; both are accepted.
FEATURES_FILES: tuple[str, ...] = ("NUSW-NB15_features.csv", "UNSW-NB15_features.csv")

# Column order of the four data files, as listed in UNSW-NB15_features.csv,
# with names lower-cased and spaces removed.
COLUMNS: tuple[str, ...] = (
    "srcip",
    "sport",
    "dstip",
    "dsport",
    "proto",
    "state",
    "dur",
    "sbytes",
    "dbytes",
    "sttl",
    "dttl",
    "sloss",
    "dloss",
    "service",
    "sload",
    "dload",
    "spkts",
    "dpkts",
    "swin",
    "dwin",
    "stcpb",
    "dtcpb",
    "smeansz",
    "dmeansz",
    "trans_depth",
    "res_bdy_len",
    "sjit",
    "djit",
    "stime",
    "ltime",
    "sintpkt",
    "dintpkt",
    "tcprtt",
    "synack",
    "ackdat",
    "is_sm_ips_ports",
    "ct_state_ttl",
    "ct_flw_http_mthd",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_srv_src",
    "ct_srv_dst",
    "ct_dst_ltm",
    "ct_src_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "attack_cat",
    "label",
)

ADDRESS_COLUMNS: tuple[str, ...] = ("srcip", "dstip")
PORT_COLUMNS: tuple[str, ...] = ("sport", "dsport")
TIME_COLUMNS: tuple[str, ...] = ("stime", "ltime")
CATEGORICAL_COLUMNS: tuple[str, ...] = ("proto", "state", "service")
LABEL_COLUMNS: tuple[str, ...] = ("attack_cat", "label")
IDENTIFIER_COLUMNS: tuple[str, ...] = (*ADDRESS_COLUMNS, *PORT_COLUMNS)

# Every column describing the flow itself: no identifiers, times or labels.
FLOW_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    c for c in COLUMNS if c not in {*IDENTIFIER_COLUMNS, *TIME_COLUMNS, *LABEL_COLUMNS}
)
NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    c for c in FLOW_FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS
)
TTL_COLUMNS: tuple[str, ...] = ("sttl", "dttl", "ct_state_ttl")

# The nine attack categories named by the dataset's authors.
ATTACK_CATEGORIES: tuple[str, ...] = (
    "Fuzzers",
    "Analysis",
    "Backdoors",
    "DoS",
    "Exploits",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
)

_EXAMPLES_PER_COLUMN = 5
_CHUNK_ROWS = 250_000


class SchemaError(ValueError):
    """Raised when source data does not match the expected structure."""


def normalise_column_name(name: str) -> str:
    return re.sub(r"\s+", "", name).lower()


def read_feature_names(path: Path) -> list[str]:
    """Column names from the features file, in order, normalised."""
    table = pd.read_csv(path, encoding="latin-1", dtype=str)
    names = {normalise_column_name(column): column for column in table.columns}
    if "name" not in names:
        raise SchemaError(f"{path.name}: no 'Name' column among {list(table.columns)}")
    return [normalise_column_name(value) for value in table[names["name"]].dropna()]


def check_feature_names(names: list[str]) -> None:
    if tuple(names) != COLUMNS:
        missing = [c for c in COLUMNS if c not in names]
        unexpected = [c for c in names if c not in COLUMNS]
        raise SchemaError(
            "UNSW-NB15_features.csv does not list the expected columns "
            f"(missing={missing}, unexpected={unexpected}; order may also differ)"
        )


def parse_ports(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Ports as integers; decimal or hexadecimal (``0x...``) text is accepted.

    Returns the parsed ports (missing where blank, ``-`` or unparseable) and a
    mask of unparseable values that were neither blank nor ``-``.
    """
    text = values.str.strip()
    absent = text.isin(["", "-"])
    hexadecimal = text.str.lower().str.startswith("0x")
    decimal = pd.to_numeric(text.where(~absent & ~hexadecimal), errors="coerce")
    parsed = decimal.astype("Float64").round().astype("Int64")
    parsed[decimal.notna() & (decimal != decimal.round())] = pd.NA
    if hexadecimal.any():
        parsed[hexadecimal] = text[hexadecimal].map(_hex).astype("Int64")
    unparseable = parsed.isna() & ~absent
    return parsed, unparseable


def _hex(value: str) -> int | None:
    try:
        return int(value, 16)
    except ValueError:
        return None


def parse_numbers(values: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Numbers as float64; returns the values, blanks and unparseable values."""
    text = values.str.strip()
    blank = text == ""
    parsed = pd.to_numeric(text.where(~blank), errors="coerce").astype("float64")
    unparseable = parsed.isna() & ~blank
    return parsed, blank, unparseable


class _Problems:
    """Counts of blank and unparseable values per column, with examples."""

    def __init__(self) -> None:
        self.blank: Counter[str] = Counter()
        self.unparseable: Counter[str] = Counter()
        self.examples: dict[str, list[str]] = {}

    def add(self, column: str, text: pd.Series, blank, unparseable) -> None:
        if blank is not None:
            self.blank[column] += int(blank.sum())
        count = int(unparseable.sum())
        if count:
            self.unparseable[column] += count
            seen = self.examples.setdefault(column, [])
            for value in text[unparseable].unique():
                if len(seen) >= _EXAMPLES_PER_COLUMN:
                    break
                if value not in seen:
                    seen.append(str(value))

    def as_dict(self) -> dict[str, dict[str, object]]:
        columns = sorted(set(self.blank) | set(self.unparseable))
        return {
            column: {
                "blank": self.blank[column],
                "unparseable": self.unparseable[column],
                "examples": self.examples.get(column, []),
            }
            for column in columns
            if self.blank[column] or self.unparseable[column]
        }


def convert(raw: pd.DataFrame, problems: _Problems) -> pd.DataFrame:
    """Typed columns from text, recording every value that does not convert."""
    out = {}
    for column in COLUMNS:
        text = raw[column]
        if column in ADDRESS_COLUMNS or column in CATEGORICAL_COLUMNS:
            out[column] = text.astype("string")
        elif column == "attack_cat":
            out[column] = text.astype("string")  # kept exactly as written
        elif column in PORT_COLUMNS:
            out[column], unparseable = parse_ports(text)
            problems.add(column, text, None, unparseable)
        elif column == "label":
            stripped = text.str.strip()
            invalid = ~stripped.isin(["0", "1"])
            if invalid.any():
                raise SchemaError(
                    f"label holds values other than 0 and 1: "
                    f"{sorted(stripped[invalid].unique())[:5]}"
                )
            out[column] = (stripped == "1").astype("int8")
        else:
            out[column], blank, unparseable = parse_numbers(text)
            problems.add(column, text, blank, unparseable)
    return pd.DataFrame(out, index=raw.index)


def read_data_file(path: Path, problems: _Problems) -> pd.DataFrame:
    """Read one headerless data file in chunks, converting as it goes."""
    check_field_counts(path)
    parts = []
    reader = pd.read_csv(
        path,
        header=None,
        names=list(COLUMNS),
        dtype=str,
        keep_default_na=False,
        encoding="latin-1",
        chunksize=_CHUNK_ROWS,
    )
    for chunk in reader:
        parts.append(convert(chunk, problems))
    return pd.concat(parts, ignore_index=True)


def check_field_counts(path: Path) -> None:
    """Fail unless every line has exactly one field per column.

    pandas fills a short line with blanks, which would be indistinguishable
    from blank values, so the fields are counted on the raw text first.
    """
    wrong, first = 0, None
    with path.open(encoding="latin-1", newline="") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip() and line.count(",") != len(COLUMNS) - 1:
                wrong += 1
                first = first or number
    if wrong:
        raise SchemaError(
            f"{path.name}: {wrong} lines do not have {len(COLUMNS)} fields "
            f"(first at line {first})"
        )


def source_fingerprint(manifest: provenance.Manifest) -> str:
    """One SHA-256 for the whole download: of every file's path and hash."""
    lines = sorted(f"{entry.path} {entry.sha256}" for entry in manifest.files)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _processed_name(data_file: str) -> str:
    return data_file.removesuffix(".csv").lower().replace("-", "_") + ".parquet"


def ingest(raw_dir: Path, manifest_path: Path, out_dir: Path) -> dict[str, object]:
    """Verify provenance, then write one Parquet file per data file."""
    manifest = provenance.load(manifest_path)
    verification = provenance.verify(manifest, raw_dir)
    if not verification.ok:
        raise SchemaError(
            "Raw files do not match their provenance manifest; re-download them "
            f"before ingesting ({verification})"
        )
    recorded = {entry.path for entry in manifest.files}
    missing = [name for name in DATA_FILES if name not in recorded]
    features = [name for name in FEATURES_FILES if name in recorded]
    if missing or len(features) != 1:
        raise SchemaError(
            f"The manifest must record {list(DATA_FILES)} and exactly one of "
            f"{list(FEATURES_FILES)}; missing data files: {missing}, "
            f"features files: {features}"
        )

    check_feature_names(read_feature_names(raw_dir / features[0]))

    out_dir.mkdir(parents=True, exist_ok=True)
    problems = _Problems()
    files = []
    for number, name in enumerate(DATA_FILES, start=1):
        logger.info("Reading %s", name)
        frame = read_data_file(raw_dir / name, problems)
        frame["source_file"] = np.int8(number)
        frame.to_parquet(out_dir / _processed_name(name), index=False)
        files.append(
            {
                "file": name,
                "rows": len(frame),
                "first_stime": _as_int(frame["stime"].min()),
                "last_stime": _as_int(frame["stime"].max()),
            }
        )
        logger.info("Wrote %s (%d rows)", _processed_name(name), len(frame))

    summary = {
        "dataset": manifest.dataset,
        "source_files": [
            {"path": entry.path, "sha256": entry.sha256} for entry in manifest.files
        ],
        "source_sha256": source_fingerprint(manifest),
        "files": files,
        "conversion_problems": problems.as_dict(),
    }
    (out_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def _as_int(value: float) -> int | None:
    return None if pd.isna(value) else int(value)


def load_processed(processed_dir: Path) -> pd.DataFrame:
    """All four files in their original order, as one frame."""
    frames = []
    for name in DATA_FILES:
        path = processed_dir / _processed_name(name)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run 'data ingest --dataset {DATASET_NAME}' first"
            )
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)
