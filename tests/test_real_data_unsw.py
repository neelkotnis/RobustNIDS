"""Regression tests against the real processed UNSW-NB15 records.

Skipped unless `robustnids data ingest --dataset unsw_nb15` has run. Expected
values come from the committed audit in reports/data_audit/unsw_nb15/ and
decision 0009; a failure means a code change altered the data the
experiments are built on.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from robustnids import splits
from robustnids.data import unsw_nb15 as schema

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed" / schema.DATASET_NAME

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(
        not (PROCESSED_DIR / "unsw_nb15_4.parquet").exists(),
        reason="processed UNSW-NB15 data not available; run 'data ingest'",
    ),
]

EXPECTED_FAMILIES = {
    "benign": 2_218_764,
    "generic": 215_481,
    "exploits": 44_525,
    "fuzzers": 24_246,
    "dos": 16_353,
    "reconnaissance": 13_987,
    "analysis": 2_677,
    "backdoors": 2_329,
    "shellcode": 1_511,
    "worms": 174,
}


@pytest.fixture(scope="module")
def records() -> pd.DataFrame:
    return schema.add_targets(schema.load_processed(PROCESSED_DIR))


def test_record_counts_per_file_and_run(records: pd.DataFrame) -> None:
    assert len(records) == 2_540_047
    per_file = records["source_file"].value_counts().sort_index().tolist()
    assert per_file == [700_001, 700_001, 700_001, 440_044]
    assert records["day"].value_counts().sort_index().tolist() == [1_087_203, 1_452_844]


def test_family_counts_match_the_documented_totals(records: pd.DataFrame) -> None:
    counts = records["family"].astype(str).value_counts().to_dict()
    assert counts == EXPECTED_FAMILIES
    held_out = {f for f, n in EXPECTED_FAMILIES.items() if f != "benign" and n >= 1000}
    assert held_out == set(schema.HELD_OUT_FAMILIES)


def test_every_family_occurs_in_both_runs(records: pd.DataFrame) -> None:
    attacks = records[records["is_attack"]]
    per_run = attacks.groupby("day", observed=True)["family"].nunique()
    assert per_run.tolist() == [9, 9]


def test_model_features_have_no_missing_values(records: pd.DataFrame) -> None:
    numeric = [
        c for c in schema.BEHAVIOURAL_COLUMNS if c not in schema.CATEGORICAL_COLUMNS
    ]
    assert not records[numeric].isna().any().any()


def test_source_fingerprint_matches_the_audit() -> None:
    summary = json.loads((PROCESSED_DIR / "ingest_summary.json").read_text("utf-8"))
    report = (ROOT / "reports" / "data_audit" / "unsw_nb15" / "report.md").read_text(
        encoding="utf-8"
    )
    assert summary["source_sha256"] in report


def test_period_forward_tests_on_the_whole_february_run(records: pd.DataFrame) -> None:
    split = splits.period_forward_split(records, seed=42, train_periods=("run1",))
    assert (split.partition == splits.TEST).sum() == 1_452_844
