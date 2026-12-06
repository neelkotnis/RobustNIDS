from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_raw_day
from robustnids import splits
from robustnids.data import cicids2017 as schema
from robustnids.data import labels
from robustnids.data.audit import row_hashes

ROWS_PER_DAY = 600  # spread evenly over 12:00-20:00, i.e. 75 flows per hour

# (day, start hour, label): each campaign lasts one hour, i.e. twelve 5-minute blocks.
CAMPAIGNS = [
    ("tuesday", 13, "FTP-Patator"),
    ("wednesday", 14, "DoS Hulk"),
    ("thursday", 13, "Infiltration - Portscan"),
    ("thursday", 15, "Web Attack - XSS"),
    ("friday", 13, "Portscan"),
    ("friday", 15, "DDoS"),
    ("friday", 17, "Botnet"),
]


def _flows() -> pd.DataFrame:
    """Synthetic five-day capture with one-hour attack campaigns."""
    days = []
    for offset, (day, capture_date) in enumerate(schema.DAY_DATES.items()):
        frame = make_raw_day(day, ROWS_PER_DAY, seed=offset)
        frame.columns = list(schema.COLUMNS)
        start = pd.Timestamp(capture_date) + timedelta(hours=12)
        frame["timestamp"] = start + pd.to_timedelta(
            np.arange(ROWS_PER_DAY) * 480 / ROWS_PER_DAY, unit="min"
        )
        frame["day"] = day
        days.append(frame)
    flows = pd.concat(days, ignore_index=True)
    flows["day"] = pd.Categorical(flows["day"], categories=list(schema.DAY_DATES))
    hour = flows["timestamp"].dt.hour
    for day, start_hour, label in CAMPAIGNS:
        flows.loc[(flows["day"] == day) & (hour == start_hour), "label"] = label
    return labels.add_targets(flows)


@pytest.fixture(scope="module")
def flows() -> pd.DataFrame:
    return _flows()


def test_allocation_keeps_groups_whole_and_respects_fractions() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 10)
    strata = np.where(groups < 50, "a", "b")

    partition = splits._allocate(groups, strata, (0.7, 0.15, 0.15), rng)

    assert splits.groups_cross_partitions(partition, groups) == 0
    for stratum in ("a", "b"):
        shares = pd.Series(partition[strata == stratum]).value_counts(normalize=True)
        assert shares["train"] == pytest.approx(0.7, abs=0.05)
        assert shares["test"] == pytest.approx(0.15, abs=0.05)


@pytest.mark.parametrize(
    "sizes", [(100, 100, 100), (900, 50, 50), (5, 300, 40), (30, 30, 30, 30)]
)
def test_small_strata_still_reach_validation_and_test(sizes) -> None:
    """Regression test: a three-block DDoS campaign was once left out of test."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    strata = np.zeros(len(groups), dtype=str)

    for seed in range(20):
        partition = splits._allocate(
            groups, strata, (0.7, 0.15, 0.15), np.random.default_rng(seed)
        )
        assert set(partition) == {"train", "validation", "test"}, (sizes, seed)


def test_zero_fractions_are_never_filled() -> None:
    groups = np.repeat(np.arange(5), 10)
    strata = np.zeros(len(groups), dtype=str)

    partition = splits._allocate(
        groups, strata, (0.8, 0.2, 0.0), np.random.default_rng(0)
    )

    assert set(partition) == {"train", "validation"}


def test_two_groups_are_not_forced_into_three_partitions() -> None:
    groups = np.repeat(np.arange(2), 10)
    strata = np.zeros(len(groups), dtype=str)

    partition = splits._allocate(
        groups, strata, (0.7, 0.15, 0.15), np.random.default_rng(0)
    )

    assert "train" in set(partition)
    assert len(set(partition)) <= 2


def test_allocation_is_reproducible_and_seed_dependent() -> None:
    groups = np.arange(200)
    strata = np.zeros(200, dtype=str)

    def allocate(seed: int) -> np.ndarray:
        return splits._allocate(
            groups, strata, (0.7, 0.15, 0.15), np.random.default_rng(seed)
        )

    assert np.array_equal(allocate(1), allocate(1))
    assert not np.array_equal(allocate(1), allocate(2))


def test_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        splits._allocate(
            np.arange(3),
            np.zeros(3, dtype=str),
            (0.5, 0.2, 0.2),
            np.random.default_rng(),
        )


def test_random_split_places_every_large_label_in_test(flows) -> None:
    split = splits.random_split(flows, seed=0)

    test_labels = set(flows.loc[split.mask(splits.TEST), "label"])
    assert {"BENIGN", "DoS Hulk", "Portscan", "DDoS"} <= test_labels


def test_duplicate_grouped_split_leaves_no_exact_copy_across_partitions(
    flows,
) -> None:
    duplicated = flows.copy()
    features = list(schema.FLOW_FEATURE_COLUMNS)
    duplicated.loc[1:300, features] = duplicated.loc[[0] * 300, features].to_numpy()
    hashes = row_hashes(duplicated, schema.FLOW_FEATURE_COLUMNS)

    split = splits.duplicate_grouped_split(duplicated, seed=0, feature_hashes=hashes)

    assert splits.groups_cross_partitions(split.partition, hashes) == 0
    assert not splits.seen_in_train(split.partition, hashes).any()


def test_random_split_does_leave_exact_copies_across_partitions(flows) -> None:
    duplicated = flows.copy()
    features = list(schema.FLOW_FEATURE_COLUMNS)
    duplicated.loc[1:300, features] = duplicated.loc[[0] * 300, features].to_numpy()
    hashes = row_hashes(duplicated, schema.FLOW_FEATURE_COLUMNS)

    split = splits.random_split(duplicated, seed=0)

    assert splits.seen_in_train(split.partition, hashes).any()


def test_time_block_split_keeps_blocks_whole_and_tests_every_family(flows) -> None:
    split = splits.time_block_split(flows, seed=0)

    blocks = splits.time_blocks(flows, splits.DEFAULT_BLOCK_MINUTES)
    assert splits.groups_cross_partitions(split.partition, blocks) == 0
    test_families = set(flows.loc[split.mask(splits.TEST), "family"])
    assert {"brute_force", "dos", "ddos", "port_scan", "botnet"} <= test_families


def test_day_forward_split_tests_only_on_later_days(flows) -> None:
    split = splits.day_forward_split(flows, seed=0)

    later = ~flows["day"].isin(splits.DEFAULT_TRAIN_DAYS).to_numpy()
    assert (split.partition[later] == splits.TEST).all()
    assert set(split.partition[~later]) == {splits.TRAIN, splits.VALIDATION}


@pytest.mark.parametrize("family", ["port_scan", "ddos", "web_attack"])
def test_leave_one_family_out_withholds_the_family_from_training(
    flows, family: str
) -> None:
    split = splits.leave_one_family_out_split(flows, family, seed=0)

    held_out = (flows["family"] == family).to_numpy()
    assert (split.partition[held_out] == splits.TEST).all()
    test_families = set(flows.loc[split.mask(splits.TEST), "family"])
    assert test_families == {family, "benign"}
    assert family not in set(flows.loc[split.mask(splits.TRAIN), "family"])


def test_leave_one_family_out_rejects_descriptive_only_families(flows) -> None:
    with pytest.raises(ValueError, match="not an evaluated family"):
        splits.leave_one_family_out_split(flows, "heartbleed", seed=0)


def test_manifest_round_trip_realigns_to_any_row_order(flows, tmp_path: Path) -> None:
    split = splits.time_block_split(flows, seed=0)
    hashes = row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    seen = splits.seen_in_train(split.partition, hashes)

    splits.save(split, flows, seen, tmp_path, source_sha256="abc")
    shuffled = flows.sample(frac=1.0, random_state=3)
    loaded = splits.load_partition(tmp_path / "time_block.parquet", shuffled)

    expected = pd.Series(split.partition, index=flows.index).loc[shuffled.index]
    assert np.array_equal(loaded, expected.to_numpy())


def test_manifest_from_other_data_is_rejected(flows, tmp_path: Path) -> None:
    split = splits.random_split(flows, seed=0)
    seen = np.zeros(len(flows), dtype=bool)
    splits.save(split, flows, seen, tmp_path, source_sha256="abc")

    with pytest.raises(ValueError, match="does not match"):
        splits.load_partition(tmp_path / "random.parquet", flows.iloc[:-5])


def test_summary_counts_every_flow_once(flows) -> None:
    split = splits.day_forward_split(flows, seed=0)
    seen = np.zeros(len(flows), dtype=bool)

    counts, stats = splits.summarise(split, flows, seen)

    assert counts.to_numpy().sum() == len(flows)
    assert stats["flows"].sum() == len(flows)
    markdown = splits.render_summary([(split, counts, stats)], "abc")
    assert "## day_forward" in markdown
