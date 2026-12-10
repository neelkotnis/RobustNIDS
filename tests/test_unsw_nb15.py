"""UNSW-NB15 ingestion and audit, on small synthetic files in the official layout."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robustnids import provenance
from robustnids.cli import main
from robustnids.data import unsw_audit
from robustnids.data import unsw_nb15 as schema

JAN = 1_421_927_415  # 22 January 2015, as in the dataset
FEB = 1_424_226_001  # 18 February 2015 UTC

# Names as the features file writes them: capitals and a stray space included.
FEATURE_FILE_NAMES = [
    {
        "sload": "Sload",
        "dload": "Dload",
        "spkts": "Spkts",
        "dpkts": "Dpkts",
        "sjit": "Sjit",
        "djit": "Djit",
        "stime": "Stime",
        "ltime": "Ltime",
        "sintpkt": "Sintpkt",
        "dintpkt": "Dintpkt",
        "ct_src_ltm": "ct_src_ ltm",
        "label": "Label",
    }.get(name, name)
    for name in schema.COLUMNS
]


def record(**overrides: str) -> dict[str, str]:
    """One record as text, consistent with the identities the audit checks."""
    values = {
        "srcip": "59.166.0.2",
        "sport": "62539",
        "dstip": "149.171.126.4",
        "dsport": "53",
        "proto": "udp",
        "state": "CON",
        "dur": "0.001",
        "sbytes": "132",
        "dbytes": "164",
        "sttl": "31",
        "dttl": "29",
        "sloss": "0",
        "dloss": "0",
        "service": "dns",
        "sload": "1056000",
        "dload": "1312000",
        "spkts": "2",
        "dpkts": "2",
        "swin": "0",
        "dwin": "0",
        "stcpb": "0",
        "dtcpb": "0",
        "smeansz": "66",
        "dmeansz": "82",
        "trans_depth": "0",
        "res_bdy_len": "0",
        "sjit": "0",
        "djit": "0",
        "stime": str(JAN),
        "ltime": str(JAN),
        "sintpkt": "0.5",
        "dintpkt": "0.5",
        "tcprtt": "0",
        "synack": "0",
        "ackdat": "0",
        "is_sm_ips_ports": "0",
        "ct_state_ttl": "0",
        "ct_flw_http_mthd": "0",
        "is_ftp_login": "0",
        "ct_ftp_cmd": "0",
        "ct_srv_src": "3",
        "ct_srv_dst": "3",
        "ct_dst_ltm": "1",
        "ct_src_ltm": "1",
        "ct_src_dport_ltm": "1",
        "ct_dst_sport_ltm": "1",
        "ct_dst_src_ltm": "1",
        "attack_cat": "",
        "label": "0",
    }
    values.update(overrides)
    return values


def attack(**overrides: str) -> dict[str, str]:
    values = {
        "srcip": "175.45.176.1",
        "sttl": "254",
        "dttl": "252",
        "attack_cat": "Exploits",
        "label": "1",
    }
    return record(**{**values, **overrides})


FILES = [
    [record(), record(sport="0x000b", dsport="-"), attack()],
    [record(stime=str(JAN + 60), ltime=str(JAN + 60)), attack(attack_cat=" Fuzzers")],
    [record(ct_ftp_cmd=" "), attack(attack_cat="Backdoor"), attack()],
    [record(stime=str(FEB), ltime=str(FEB)), attack(stime=str(FEB), ltime=str(FEB))],
]


def write_raw(directory: Path, files=FILES, names=FEATURE_FILE_NAMES) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    features = pd.DataFrame(
        {
            "No.": range(1, len(names) + 1),
            "Name": names,
            "Type ": "x",
            "Description": "y",
        }
    )
    features.to_csv(directory / schema.FEATURES_FILES[0], index=False)
    for name, rows in zip(schema.DATA_FILES, files, strict=True):
        lines = [",".join(row[c] for c in schema.COLUMNS) for row in rows]
        (directory / name).write_text("\n".join(lines) + "\n", encoding="latin-1")
    manifest = provenance.record(
        directory, "unsw_nb15", "https://example.org", date.today()
    )
    manifest_path = directory.parent / "manifest.json"
    provenance.save(manifest, manifest_path)
    return manifest_path


def test_feature_names_are_normalised_and_checked(tmp_path: Path) -> None:
    write_raw(tmp_path / "raw")
    names = schema.read_feature_names(tmp_path / "raw" / schema.FEATURES_FILES[0])
    schema.check_feature_names(names)  # "ct_src_ ltm" and "Label" normalise

    with pytest.raises(schema.SchemaError, match="missing=\\['dur'\\]"):
        schema.check_feature_names([n for n in names if n != "dur"])


def test_ingest_converts_every_column_and_counts_problems(tmp_path: Path) -> None:
    manifest = write_raw(tmp_path / "raw")
    summary = schema.ingest(tmp_path / "raw", manifest, tmp_path / "out")
    frame = schema.load_processed(tmp_path / "out")

    assert [f["rows"] for f in summary["files"]] == [3, 2, 3, 2]
    assert list(frame["source_file"]) == [1, 1, 1, 2, 2, 3, 3, 3, 4, 4]
    assert frame.loc[1, "sport"] == 11  # hexadecimal port
    assert pd.isna(frame.loc[1, "dsport"])  # "-"
    assert frame["label"].dtype == "int8"
    assert frame["dur"].dtype == "float64"
    # Labels are kept exactly as written, spaces included.
    assert frame.loc[4, "attack_cat"] == " Fuzzers"
    assert summary["conversion_problems"]["ct_ftp_cmd"]["blank"] == 1
    assert summary["source_sha256"] == schema.source_fingerprint(
        provenance.load(manifest)
    )


def test_ingest_rejects_unparseable_labels_and_short_rows(tmp_path: Path) -> None:
    bad_label = [rows[:] for rows in FILES]
    bad_label[0] = [record(label="2")]
    with pytest.raises(schema.SchemaError, match="label holds"):
        schema.ingest(
            tmp_path / "a", write_raw(tmp_path / "a", bad_label), tmp_path / "o"
        )

    directory = tmp_path / "b"
    write_raw(directory)
    (directory / schema.DATA_FILES[0]).write_text("1,2,3\n", encoding="latin-1")
    manifest = provenance.record(
        directory, "unsw_nb15", "https://example.org", date.today()
    )
    provenance.save(manifest, tmp_path / "b.json")
    with pytest.raises(schema.SchemaError, match="do not have 49 fields"):
        schema.ingest(directory, tmp_path / "b.json", tmp_path / "o")


def test_ingest_refuses_files_that_fail_provenance(tmp_path: Path) -> None:
    manifest = write_raw(tmp_path / "raw")
    with (tmp_path / "raw" / schema.DATA_FILES[1]).open("a", encoding="latin-1") as f:
        f.write("tampered\n")
    with pytest.raises(schema.SchemaError, match="provenance"):
        schema.ingest(tmp_path / "raw", manifest, tmp_path / "out")


def test_capture_runs_split_at_long_gaps() -> None:
    stime = pd.Series([JAN, JAN + 100, FEB, JAN + 50, FEB + 10])
    assert list(unsw_audit.capture_runs(stime)) == [1, 1, 2, 1, 2]


def test_one_rule_measures_how_well_a_value_separates_labels() -> None:
    frame = pd.DataFrame({"sttl": [31, 31, 31, 254, 254], "label": [0, 0, 1, 1, 1]})
    result = unsw_audit.one_rule(frame, ("sttl",))
    assert result["accuracy"] == pytest.approx(4 / 5)
    assert result["majority_class_accuracy"] == pytest.approx(3 / 5)


def test_identity_checks_reveal_a_constant_factor(tmp_path: Path) -> None:
    manifest = write_raw(tmp_path / "raw")
    schema.ingest(tmp_path / "raw", manifest, tmp_path / "out")
    frame = schema.load_processed(tmp_path / "out")
    frame["sload"] = 4 * frame["sbytes"] / frame["dur"]  # half the 8 * bytes formula
    table = unsw_audit.identity_checks(frame)

    assert table.loc["sload = 8 * sbytes / dur", "share"] == 0
    assert table.loc["sload = 8 * sbytes / dur", "ratio_q0.5"] == pytest.approx(0.5)
    assert table.loc["dload = 8 * dbytes / dur", "share"] == 1
    # With two packets per direction, (n - 1) / n halves the plain formula.
    halved = "sload = 8 * sbytes * (spkts - 1) / (spkts * dur)"
    assert table.loc[halved, "share"] == 1
    assert table.loc["smeansz = sbytes / spkts", "share"] == 1
    assert table.loc["ltime - stime = dur (within 1 s)", "share"] == 1


def test_duplicates_and_label_conflicts_are_counted() -> None:
    rows = [record(), record(), attack(), attack(), record(sttl="254", dttl="252")]
    frame = pd.DataFrame(rows)
    for column in schema.NUMERIC_FEATURE_COLUMNS:
        frame[column] = frame[column].astype(float)
    frame["label"] = frame["label"].astype(int)
    facts, per_label = unsw_audit.duplicate_analysis(frame)

    # attack() and the last record share every feature but carry different labels.
    assert facts["repeated_feature_vectors"] == 3
    assert facts["conflicting_vectors"] == 1
    assert facts["records_in_conflicting_vectors"] == 3
    assert per_label.loc[0, "repeated"] == 2  # the second normal and the last


def test_cli_ingests_and_audits_unsw_nb15(tmp_path: Path) -> None:
    manifest = write_raw(tmp_path / "raw")
    processed, report = tmp_path / "processed", tmp_path / "report"
    common = ["--dataset", "unsw_nb15"]
    assert (
        main(
            [
                "data",
                "ingest",
                *common,
                "--raw-dir",
                str(tmp_path / "raw"),
                "--manifest",
                str(manifest),
                "--out-dir",
                str(processed),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "data",
                "audit",
                *common,
                "--processed-dir",
                str(processed),
                "--report-dir",
                str(report),
            ]
        )
        == 0
    )

    text = (report / "report.md").read_text(encoding="utf-8")
    assert "## Capture runs" in text
    assert "' Fuzzers'" in text  # the raw spelling, quoted
    runs = pd.read_csv(report / "tables" / "runs.csv")
    assert list(runs["records"]) == [8, 2]
    files = pd.read_csv(report / "tables" / "files_and_runs.csv", index_col=0)
    assert files.loc[4].tolist() == [0, 2]
    missing = pd.read_csv(report / "tables" / "missing_by_group.csv", index_col=0)
    # The one blank ct_ftp_cmd is a normal record in run 1 (4 such records).
    assert missing.loc["ct_ftp_cmd", "run 1, label 0"] == pytest.approx(1 / 4)
    assert missing.loc["ct_ftp_cmd", "run 1, label 1"] == 0
    assert np.isclose(
        pd.read_csv(report / "tables" / "ttl_separability.csv", index_col=0).loc[
            "sttl", "accuracy"
        ],
        1.0,
    )


def test_ingest_needs_exactly_one_features_file(tmp_path: Path) -> None:
    directory = tmp_path / "raw"
    write_raw(directory)
    (directory / schema.FEATURES_FILES[0]).rename(directory / "other.csv")
    manifest = provenance.record(
        directory, "unsw_nb15", "https://example.org", date.today()
    )
    provenance.save(manifest, tmp_path / "m.json")
    with pytest.raises(schema.SchemaError, match="exactly one of"):
        schema.ingest(directory, tmp_path / "m.json", tmp_path / "out")
