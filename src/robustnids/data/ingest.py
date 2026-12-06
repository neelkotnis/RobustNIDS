"""Convert the raw CIC-IDS2017 archive into validated, typed Parquet files.

Ingestion only changes representation: column names become snake_case, values
get explicit types and timestamps are parsed. No rows are dropped and no values
are cleaned here; infinite and missing values are measured by the audit and
handled later by preprocessing fitted on training data only.
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO

import pandas as pd

from robustnids import provenance
from robustnids.data import cicids2017 as schema

logger = logging.getLogger(__name__)

SUMMARY_FILENAME = "ingest_summary.json"


class SchemaError(ValueError):
    """Raised when source data does not match the expected structure."""


@dataclass(frozen=True)
class DaySummary:
    day: str
    rows: int
    first_timestamp: str
    last_timestamp: str
    rows_outside_capture_date: int


def _raw_dtypes() -> dict[str, str]:
    """Types keyed by raw header; flow statistics are float64 throughout.

    float64 is kept deliberately: durations reach about 1.2e8 microseconds, beyond
    the range float32 represents exactly, and the audit checks exact identities.
    """
    raw_to_clean = dict(zip(schema.RAW_COLUMNS, schema.COLUMNS, strict=True))
    dtypes = {raw: "float64" for raw in schema.RAW_COLUMNS}
    for raw, clean in raw_to_clean.items():
        if clean in schema.NON_FLOAT_DTYPES:
            dtypes[raw] = schema.NON_FLOAT_DTYPES[clean]
    dtypes["Timestamp"] = "string"
    return dtypes


def read_day(stream: IO[bytes], day: str) -> pd.DataFrame:
    """Read one daily CSV, enforcing the exact expected header."""
    header = stream.readline().decode("utf-8-sig").rstrip("\r\n").split(",")
    if tuple(header) != schema.RAW_COLUMNS:
        missing = sorted(set(schema.RAW_COLUMNS) - set(header))
        extra = sorted(set(header) - set(schema.RAW_COLUMNS))
        raise SchemaError(
            f"{day}: header does not match the expected schema "
            f"(missing={missing}, unexpected={extra}, order may also differ)"
        )

    frame = pd.read_csv(
        stream,
        header=None,
        names=list(schema.RAW_COLUMNS),
        dtype=_raw_dtypes(),
        encoding="utf-8",
    )
    frame.columns = list(schema.COLUMNS)

    timestamps = pd.to_datetime(frame["timestamp"], format="ISO8601", errors="coerce")
    unparsed = int(timestamps.isna().sum())
    if unparsed:
        raise SchemaError(f"{day}: {unparsed} timestamps could not be parsed")
    frame["timestamp"] = timestamps
    return frame


def _summarise(day: str, frame: pd.DataFrame) -> DaySummary:
    on_capture_date = frame["timestamp"].dt.date == schema.DAY_DATES[day]
    return DaySummary(
        day=day,
        rows=len(frame),
        first_timestamp=str(frame["timestamp"].min()),
        last_timestamp=str(frame["timestamp"].max()),
        rows_outside_capture_date=int((~on_capture_date).sum()),
    )


def _single_archive(manifest: provenance.Manifest) -> str:
    archives = [entry.path for entry in manifest.files if entry.path.endswith(".zip")]
    if len(archives) != 1:
        raise SchemaError(f"Expected one .zip in the manifest, found {archives}")
    return archives[0]


def ingest(raw_dir: Path, manifest_path: Path, out_dir: Path) -> list[DaySummary]:
    """Verify provenance, then write one Parquet file per capture day."""
    manifest = provenance.load(manifest_path)
    verification = provenance.verify(manifest, raw_dir)
    if not verification.ok:
        raise SchemaError(
            "Raw files do not match their provenance manifest; re-download them "
            f"before ingesting ({verification})"
        )

    archive_name = _single_archive(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    with zipfile.ZipFile(raw_dir / archive_name) as archive:
        members = set(archive.namelist())
        expected = {f"{day}.csv" for day in schema.DAY_DATES}
        if members != expected:
            raise SchemaError(
                f"Archive contents differ from the expected daily files: "
                f"missing={sorted(expected - members)}, "
                f"unexpected={sorted(members - expected)}"
            )

        for day in schema.DAY_DATES:
            logger.info("Reading %s.csv", day)
            with archive.open(f"{day}.csv") as stream:
                frame = read_day(stream, day)
            frame.to_parquet(out_dir / f"{day}.parquet", index=False)
            summaries.append(_summarise(day, frame))
            logger.info("Wrote %s.parquet (%d rows)", day, len(frame))

    source = next(entry for entry in manifest.files if entry.path == archive_name)
    summary = {
        "dataset": manifest.dataset,
        "source_file": source.path,
        "source_sha256": source.sha256,
        "days": [asdict(item) for item in summaries],
    }
    (out_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summaries


def load_processed(processed_dir: Path) -> pd.DataFrame:
    """Load all days into one frame with an ordered ``day`` column."""
    frames = []
    for day in schema.DAY_DATES:
        path = processed_dir / f"{day}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run 'data ingest' first")
        frames.append(pd.read_parquet(path).assign(day=day))
    combined = pd.concat(frames, ignore_index=True)
    combined["day"] = pd.Categorical(
        combined["day"], categories=list(schema.DAY_DATES), ordered=True
    )
    return combined
