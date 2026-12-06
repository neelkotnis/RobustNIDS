"""Regression tests against the real processed dataset.

They run automatically wherever `robustnids data ingest` has produced the
processed files, and are skipped elsewhere (for example in CI, where the
dataset is not available). Expected values come from the committed audit in
reports/data_audit/cicids2017_improved/; a failure means a code change altered
the data the experiments are built on.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from robustnids import provenance
from robustnids.data import audit, ingest, labels
from robustnids.data import cicids2017 as schema

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed" / schema.DATASET_NAME
MANIFEST = ROOT / "data" / "manifests" / f"{schema.DATASET_NAME}.json"

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(
        not (PROCESSED_DIR / "friday.parquet").exists(),
        reason="processed CIC-IDS2017 data not available; run 'data ingest'",
    ),
]

EXPECTED_ROWS_PER_DAY = {
    "monday": 371_624,
    "tuesday": 322_078,
    "wednesday": 496_641,
    "thursday": 362_076,
    "friday": 547_557,
}
EXPECTED_FAMILY_COUNTS = {
    "benign": 1_594_545,  # 1,582,566 BENIGN + 11,979 Attempted
    "port_scan": 230_833,
    "dos": 171_634,
    "ddos": 95_144,
    "brute_force": 6_933,
    "botnet": 736,
    "web_attack": 104,
    "infiltration": 36,
    "heartbleed": 11,
}


@pytest.fixture(scope="module")
def flows():
    return labels.add_targets(ingest.load_processed(PROCESSED_DIR))


def test_processed_data_comes_from_the_committed_source_file() -> None:
    summary = json.loads((PROCESSED_DIR / ingest.SUMMARY_FILENAME).read_text())
    manifest = provenance.load(MANIFEST)

    assert summary["source_sha256"] == manifest.files[0].sha256


def test_rows_per_day_match_the_audit(flows) -> None:
    counts = flows["day"].value_counts().to_dict()

    assert counts == EXPECTED_ROWS_PER_DAY


def test_family_counts_match_the_findings(flows) -> None:
    counts = flows["family"].value_counts().to_dict()

    assert counts == EXPECTED_FAMILY_COUNTS
    assert int(flows["attempted"].sum()) == 11_979


def test_each_attack_family_appears_on_the_documented_days(flows) -> None:
    attacks = flows[flows["is_attack"]]
    days = attacks.groupby("family", observed=True)["day"].unique()

    assert set(days["port_scan"]) == {"thursday", "friday"}
    assert set(days["dos"]) == {"wednesday"}
    assert set(flows.loc[flows["day"] == "monday", "family"]) == {"benign"}


def test_derived_feature_identities_still_hold(flows) -> None:
    checks = audit.identity_checks(flows)

    assert (checks["share_holding"] == 1.0).all()


def test_only_the_documented_benign_attack_conflicts_remain(flows) -> None:
    hashes = audit.row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    is_attack = flows["is_attack"].to_numpy()
    attack_hashes = np.unique(hashes[is_attack])
    benign_hashes = np.unique(hashes[~is_attack])
    mixed = np.intersect1d(attack_hashes, benign_hashes)

    assert len(mixed) == 14
    assert int(np.isin(hashes, mixed).sum()) == 2_678
