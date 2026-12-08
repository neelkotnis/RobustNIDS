"""Regression tests against the real processed dataset.

They run automatically wherever `robustnids data ingest` has produced the
processed files, and are skipped elsewhere (for example in CI, where the
dataset is not available). Expected values come from the committed audit in
reports/data_audit/cicids2017_improved/; a failure means a code change altered
the data the experiments are built on.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import read_json
from robustnids import provenance, splits
from robustnids.adversarial import defences, perturb
from robustnids.adversarial.constraints import satisfies_constraints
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
    summary = read_json(PROCESSED_DIR / ingest.SUMMARY_FILENAME)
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


@pytest.fixture(scope="module")
def built(flows):
    return splits.build_all(flows, seed=42)


def _split(built, name):
    return next(split for split in built[0] if split.name == name)


def test_flows_are_identified_uniquely_by_day_and_id(flows) -> None:
    assert not flows[list(splits.MANIFEST_KEY)].duplicated().any()


def test_held_out_families_never_reach_training_or_validation(flows, built) -> None:
    for family in labels.EVALUATED_FAMILIES:
        split = _split(built, f"loo_{family}")
        held_out = (flows["family"] == family).to_numpy()

        assert (split.partition[held_out] == splits.TEST).all(), family
        assert held_out[split.mask(splits.TEST)].any(), family


def test_day_forward_never_trains_on_later_days(flows, built) -> None:
    split = _split(built, "day_forward")
    later = ~flows["day"].isin(splits.DEFAULT_TRAIN_DAYS).to_numpy()

    assert (split.partition[later] == splits.TEST).all()


def test_time_blocks_stay_whole_and_every_evaluated_family_is_tested(
    flows, built
) -> None:
    split = _split(built, "time_block")
    blocks = splits.time_blocks(flows, splits.DEFAULT_BLOCK_MINUTES)

    assert splits.groups_cross_partitions(split.partition, blocks) == 0
    tested = set(flows.loc[split.mask(splits.TEST), "family"])
    assert set(labels.EVALUATED_FAMILIES) <= tested


def test_grouping_by_vector_removes_the_random_split_memorisation(flows, built) -> None:
    hashes = built[1]
    is_attack = flows["is_attack"].to_numpy()

    def attacks_seen(name: str) -> float:
        split = _split(built, name)
        test_attacks = split.mask(splits.TEST) & is_attack
        return float(splits.seen_in_train(split.partition, hashes)[test_attacks].mean())

    assert attacks_seen("random") > 0.3  # the audit measured 44% at 80/20
    assert attacks_seen("duplicate_grouped") == 0.0


def test_size_recomputation_reproduces_every_recorded_feature(flows) -> None:
    """Padding by 0 bytes recomputes every size feature from its components."""
    known = perturb.padding_allowed(flows, 0.0)
    original = flows.loc[known]
    recomputed = perturb._pad(original, 0.0)  # recompute only; nothing is added

    mismatched = {}
    for column in schema.FLOW_FEATURE_COLUMNS:
        new = recomputed[column].to_numpy(dtype=float)
        old = original[column].to_numpy(dtype=float)
        if column.endswith("packet_length_std"):
            # Recomputed through sums of squares: compare variances, with rounding
            # relative to the squared mean, as in the A5 check.
            mean = original[column.replace("_std", "_mean")].to_numpy(dtype=float)
            same = np.abs(new**2 - old**2) <= 1e-6 * old**2 + 1e-9 * mean**2 + 1e-9
        else:
            same = (new == old) | np.isclose(new, old, rtol=1e-6, atol=1e-9)
        if not same.all():
            mismatched[column] = int((~same).sum())
    assert known.sum() > 500_000
    assert not mismatched, mismatched


def test_perturbable_flows_satisfy_the_validator_before_and_after(flows) -> None:
    attacks = flows[flows["is_attack"]]
    benign = flows[~flows["is_attack"]].sample(200_000, random_state=0)
    subset = pd.concat([attacks, benign])
    perturbed, applied = perturb.apply(subset, perturb.Perturbation(1.5, 64))

    assert applied.any()
    assert satisfies_constraints(subset.loc[applied]).all()
    assert satisfies_constraints(perturbed.loc[applied]).all()


def test_random_augmentation_of_real_attacks_passes_the_validator(flows) -> None:
    """Perturbation augmentation (D2) on real attacks: every added flow is valid."""
    attacks = flows[flows["is_attack"]]
    shuffled = attacks.sample(frac=1.0, random_state=0)
    sample = shuffled.groupby("family", observed=True).head(2_000)
    choices = defences.random_choices(
        defences.allowed_pairs(sample), np.random.default_rng(0)
    )
    added, counts = defences.apply_choices(sample, choices)

    assert counts["invalid_perturbations"] == 0
    assert counts["added"] > 0.9 * len(sample)  # reach was >= 99.7% in every family
    assert satisfies_constraints(added).all()
