import io
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_raw_day, write_archive
from robustnids import provenance
from robustnids.data import cicids2017 as schema
from robustnids.data import ingest


def _prepare(tmp_path: Path, **archive_options) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    write_archive(raw_dir / "data.zip", **archive_options)
    manifest_path = tmp_path / "manifest.json"
    manifest = provenance.record(
        raw_dir, "toy", "https://example.org", date(2026, 1, 1)
    )
    provenance.save(manifest, manifest_path)
    return raw_dir, manifest_path


def _csv_stream(frame: pd.DataFrame) -> io.BytesIO:
    return io.BytesIO(frame.to_csv(index=False).encode("utf-8"))


def test_ingest_writes_one_typed_parquet_per_day(tmp_path: Path) -> None:
    raw_dir, manifest_path = _prepare(tmp_path, rows_per_day=20)
    out_dir = tmp_path / "processed"

    summaries = ingest.ingest(raw_dir, manifest_path, out_dir)

    assert [s.day for s in summaries] == list(schema.DAY_DATES)
    assert all(s.rows == 20 and s.rows_outside_capture_date == 0 for s in summaries)
    monday = pd.read_parquet(out_dir / "monday.parquet")
    assert list(monday.columns) == list(schema.COLUMNS)
    assert monday["dst_port"].dtype == "int32"
    assert monday["flow_duration"].dtype == "float64"
    assert pd.api.types.is_datetime64_any_dtype(monday["timestamp"])


def test_ingest_summary_links_output_to_source_hash(tmp_path: Path) -> None:
    raw_dir, manifest_path = _prepare(tmp_path)
    out_dir = tmp_path / "processed"

    ingest.ingest(raw_dir, manifest_path, out_dir)

    summary = json.loads((out_dir / ingest.SUMMARY_FILENAME).read_text())
    expected_hash = provenance.load(manifest_path).files[0].sha256
    assert summary["source_sha256"] == expected_hash


def test_ingest_refuses_files_that_fail_provenance(tmp_path: Path) -> None:
    raw_dir, manifest_path = _prepare(tmp_path)
    write_archive(raw_dir / "data.zip", rows_per_day=21)

    with pytest.raises(ingest.SchemaError, match="provenance"):
        ingest.ingest(raw_dir, manifest_path, tmp_path / "processed")


def test_ingest_rejects_archive_with_a_missing_day(tmp_path: Path) -> None:
    raw_dir, manifest_path = _prepare(tmp_path, skip_day="wednesday")

    with pytest.raises(ingest.SchemaError, match="wednesday.csv"):
        ingest.ingest(raw_dir, manifest_path, tmp_path / "processed")


def test_read_day_rejects_an_unexpected_header() -> None:
    frame = make_raw_day("monday", 3).rename(columns={"Flow Duration": "Duration"})

    with pytest.raises(ingest.SchemaError, match="Flow Duration"):
        ingest.read_day(_csv_stream(frame), "monday")


def test_read_day_keeps_infinite_and_missing_values_for_the_audit() -> None:
    frame = make_raw_day("monday", 3).astype({"Flow Bytes/s": "object"})
    frame.loc[0, "Flow Bytes/s"] = "Infinity"
    frame.loc[1, "Flow Bytes/s"] = ""

    result = ingest.read_day(_csv_stream(frame), "monday")

    assert np.isposinf(result.loc[0, "flow_bytes_per_s"])
    assert np.isnan(result.loc[1, "flow_bytes_per_s"])


def test_rows_outside_the_capture_date_are_counted(tmp_path: Path) -> None:
    frame = make_raw_day("monday", 4)
    frame.loc[0, "Timestamp"] = "2017-07-04 00:00:01.000000"

    parsed = ingest.read_day(_csv_stream(frame), "monday")

    assert ingest._summarise("monday", parsed).rows_outside_capture_date == 1


def test_load_processed_combines_days_in_capture_order(tmp_path: Path) -> None:
    raw_dir, manifest_path = _prepare(tmp_path, rows_per_day=5)
    out_dir = tmp_path / "processed"
    ingest.ingest(raw_dir, manifest_path, out_dir)

    combined = ingest.load_processed(out_dir)

    assert len(combined) == 25
    assert list(combined["day"].cat.categories) == list(schema.DAY_DATES)
