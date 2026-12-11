"""Evaluation split regimes and their saved manifests (decision 0004).

Every regime assigns each flow to ``train``, ``validation``, ``test`` or
``excluded``. Regimes differ in what is kept together, and therefore in what
kind of leakage they prevent:

- ``random``: individual flows, stratified by label. Diagnostic baseline only;
  identical flows and whole attack campaigns span the partitions.
- ``duplicate_grouped``: identical flow-feature vectors stay together, so no
  test flow has an exact copy in training. Campaigns still span partitions.
- ``time_block``: contiguous blocks of capture time stay together, stratified by
  the attack family dominating each block. Removes exact repeats close in time,
  but one campaign can still contribute blocks to several partitions.
- ``day_forward``: train and validate on earlier days, test on later days, so
  test traffic is later in time and contains unseen attack families.
- ``leave_one_family_out``: one attack family is removed from training and
  validation and tested on entirely; the other families' test flows are
  excluded so the test set holds only benign traffic and the unseen family.
- ``period_forward``: day-forward for UNSW-NB15, whose periods are its two
  capture runs (decision 0009).

Splits are saved as manifests keyed by ``(day, id)`` and are never regenerated
implicitly; experiments load the saved manifest.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data import unsw_nb15
from robustnids.data.audit import markdown_table, row_hashes
from robustnids.data.cicids2017 import DAY_DATES, FLOW_FEATURE_COLUMNS
from robustnids.data.labels import BENIGN_FAMILY, EVALUATED_FAMILIES

TRAIN, VALIDATION, TEST, EXCLUDED = "train", "validation", "test", "excluded"
PARTITIONS: tuple[str, ...] = (TRAIN, VALIDATION, TEST, EXCLUDED)
DEFAULT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)
DEFAULT_BLOCK_MINUTES = 5  # decision 0005
DEFAULT_TRAIN_DAYS: tuple[str, ...] = ("monday", "tuesday")
MANIFEST_KEY = ("day", "id")


@dataclass
class Split:
    name: str
    regime: str
    partition: np.ndarray
    params: dict[str, object] = field(default_factory=dict)

    def mask(self, partition: str) -> np.ndarray:
        return self.partition == partition


def _allocate(
    groups: np.ndarray,
    strata: np.ndarray,
    fractions: Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign whole groups to train/validation/test, separately per stratum.

    Within a stratum, groups are shuffled; each group goes to the partition in
    which the midpoint of its rows falls, so partitions hold roughly their share
    of the stratum's rows. A stratum with three or more groups always gives at
    least one group to validation and to test (where their fraction is positive),
    so a short attack campaign cannot be missing from the test set.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Fractions must sum to 1, got {fractions}")
    # np.unique returns (values, first indices, inverse) in this fixed order.
    _, first_row, group_index = np.unique(
        groups, return_index=True, return_inverse=True
    )
    group_size = np.bincount(group_index)
    group_stratum = strata[first_row]
    train_cut, validation_cut = np.cumsum(fractions)[:2]

    group_partition = np.empty(len(group_size), dtype=object)
    for stratum in np.unique(group_stratum):
        members = rng.permutation(np.flatnonzero(group_stratum == stratum))
        sizes = group_size[members]
        midpoint = (np.cumsum(sizes) - sizes / 2) / sizes.sum()
        assigned = np.where(
            midpoint < train_cut,
            TRAIN,
            np.where(midpoint < validation_cut, VALIDATION, TEST),
        ).astype(object)
        _ensure_each_partition(assigned, fractions)
        group_partition[members] = assigned
    return group_partition[group_index]


def _ensure_each_partition(assigned: np.ndarray, fractions: Sequence[float]) -> None:
    """Give an empty test or validation partition one group, in place.

    The group is taken from the end of the shuffled order, and only from a
    partition that keeps at least one group afterwards.
    """
    if len(assigned) < 3:
        return
    for partition, fraction in ((TEST, fractions[2]), (VALIDATION, fractions[1])):
        if fraction <= 0 or (assigned == partition).any():
            continue
        sizes = {p: int((assigned == p).sum()) for p in (TRAIN, VALIDATION, TEST)}
        donors = [i for i, p in enumerate(assigned) if sizes[p] > 1]
        if donors:
            assigned[donors[-1]] = partition


def time_blocks(frame: pd.DataFrame, minutes: int) -> np.ndarray:
    """Integer block id per flow: capture day plus ``minutes``-long window."""
    timestamps = frame["timestamp"]
    minute_of_day = (timestamps - timestamps.dt.normalize()).dt.total_seconds() // 60
    day_code = frame["day"].cat.codes.to_numpy().astype(np.int64)
    return day_code * 10_000 + (minute_of_day.to_numpy() // minutes).astype(np.int64)


def block_strata(frame: pd.DataFrame, blocks: np.ndarray) -> np.ndarray:
    """Stratum per flow: its day and the attack family dominating its block."""
    attacks = pd.DataFrame(
        {"block": blocks, "family": frame["family"].astype("string").to_numpy()}
    )[frame["is_attack"].to_numpy()]
    dominant = attacks.groupby("block")["family"].agg(
        lambda s: s.value_counts().index[0]
    )
    block_family = pd.Series(blocks).map(dominant).fillna(BENIGN_FAMILY)
    return (
        frame["day"].astype("string").to_numpy() + "/" + block_family.to_numpy()
    ).astype(str)


def random_split(
    frame: pd.DataFrame,
    seed: int,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    strata: str = "label",
) -> Split:
    rng = np.random.default_rng(seed)
    labels = frame[strata].astype("string").to_numpy().astype(str)
    partition = _allocate(np.arange(len(frame)), labels, fractions, rng)
    return Split("random", "random", partition, {"seed": seed, "fractions": fractions})


def duplicate_grouped_split(
    frame: pd.DataFrame,
    seed: int,
    feature_hashes: np.ndarray,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    strata: str = "label",
) -> Split:
    rng = np.random.default_rng(seed)
    labels = frame[strata].astype("string").to_numpy().astype(str)
    partition = _allocate(feature_hashes, labels, fractions, rng)
    params = {"seed": seed, "fractions": fractions}
    return Split("duplicate_grouped", "duplicate_grouped", partition, params)


def time_block_split(
    frame: pd.DataFrame,
    seed: int,
    minutes: int = DEFAULT_BLOCK_MINUTES,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> Split:
    rng = np.random.default_rng(seed)
    blocks = time_blocks(frame, minutes)
    partition = _allocate(blocks, block_strata(frame, blocks), fractions, rng)
    params = {"seed": seed, "block_minutes": minutes, "fractions": fractions}
    return Split("time_block", "time_block", partition, params)


def day_forward_split(
    frame: pd.DataFrame,
    seed: int,
    train_days: Sequence[str] = DEFAULT_TRAIN_DAYS,
    minutes: int = DEFAULT_BLOCK_MINUTES,
    validation_fraction: float = 0.2,
) -> Split:
    """Train and validate on ``train_days`` (time blocks); test on later days.

    Validation comes from held-out blocks of the training days, so model
    selection never sees the later days or their attack families.
    """
    unknown = set(train_days) - set(DAY_DATES)
    if unknown:
        raise ValueError(f"Unknown days: {sorted(unknown)}")
    partition = _forward_partition(
        frame, seed, train_days, minutes, validation_fraction
    )
    params = {
        "seed": seed,
        "train_days": list(train_days),
        "block_minutes": minutes,
        "validation_fraction": validation_fraction,
    }
    return Split("day_forward", "day_forward", partition, params)


def period_forward_split(
    frame: pd.DataFrame,
    seed: int,
    train_periods: Sequence[str],
    minutes: int = DEFAULT_BLOCK_MINUTES,
    validation_fraction: float = 0.2,
) -> Split:
    """As day-forward, for datasets whose periods are capture runs (UNSW-NB15)."""
    unknown = set(train_periods) - set(frame["day"].astype("string").unique())
    if unknown:
        raise ValueError(f"Unknown periods: {sorted(unknown)}")
    partition = _forward_partition(
        frame, seed, train_periods, minutes, validation_fraction
    )
    params = {
        "seed": seed,
        "train_periods": list(train_periods),
        "block_minutes": minutes,
        "validation_fraction": validation_fraction,
    }
    return Split("period_forward", "period_forward", partition, params)


def _forward_partition(
    frame: pd.DataFrame,
    seed: int,
    train_periods: Sequence[str],
    minutes: int,
    validation_fraction: float,
) -> np.ndarray:
    """Time blocks of the training periods to train and validation; the rest to test."""
    rng = np.random.default_rng(seed)
    in_train = frame["day"].isin(train_periods).to_numpy()
    partition = np.full(len(frame), TEST, dtype=object)
    subset = frame[in_train]
    blocks = time_blocks(subset, minutes)
    partition[in_train] = _allocate(
        blocks,
        block_strata(subset, blocks),
        (1 - validation_fraction, validation_fraction, 0.0),
        rng,
    )
    return partition


def leave_one_family_out_split(
    frame: pd.DataFrame,
    family: str,
    seed: int,
    minutes: int = DEFAULT_BLOCK_MINUTES,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    families: Sequence[str] = EVALUATED_FAMILIES,
) -> Split:
    """Hold out one attack family: absent from training, all of it in test."""
    if family not in families:
        raise ValueError(
            f"{family!r} is not an evaluated family; choose from {list(families)}"
        )
    base = time_block_split(frame, seed, minutes, fractions).partition.copy()
    held_out = (frame["family"] == family).to_numpy()
    other_attack = frame["is_attack"].to_numpy() & ~held_out
    base[other_attack & (base == TEST)] = EXCLUDED
    base[held_out] = TEST
    params = {"seed": seed, "held_out_family": family, "block_minutes": minutes}
    return Split(f"loo_{family}", "leave_one_family_out", base, params)


def seed_dir(base: Path, seed: int) -> Path:
    """Directory holding the manifests built with one split seed."""
    return base / f"seed{seed}"


def build_all(
    frame: pd.DataFrame,
    seed: int,
    minutes: int = DEFAULT_BLOCK_MINUTES,
    feature_hashes: np.ndarray | None = None,
) -> tuple[list[Split], np.ndarray]:
    """Every regime used in the experiments, plus the feature hashes they share."""
    if feature_hashes is None:
        feature_hashes = row_hashes(frame, FLOW_FEATURE_COLUMNS)
    splits = [
        random_split(frame, seed),
        duplicate_grouped_split(frame, seed, feature_hashes),
        time_block_split(frame, seed, minutes),
        day_forward_split(frame, seed, minutes=minutes),
        *(
            leave_one_family_out_split(frame, family, seed, minutes)
            for family in EVALUATED_FAMILIES
        ),
    ]
    return splits, feature_hashes


def build_all_unsw(
    frame: pd.DataFrame,
    seed: int,
    minutes: int = DEFAULT_BLOCK_MINUTES,
    feature_hashes: np.ndarray | None = None,
) -> tuple[list[Split], np.ndarray]:
    """Every UNSW-NB15 regime (decision 0009), plus the feature hashes they share.

    Duplicates are judged on the behavioural feature set, the features a model
    sees; random splits are stratified by family rather than by binary label.
    """
    if feature_hashes is None:
        feature_hashes = row_hashes(frame, unsw_nb15.BEHAVIOURAL_COLUMNS)
    splits = [
        random_split(frame, seed, strata="family"),
        duplicate_grouped_split(frame, seed, feature_hashes, strata="family"),
        time_block_split(frame, seed, minutes),
        period_forward_split(frame, seed, ("run1",), minutes=minutes),
        *(
            leave_one_family_out_split(
                frame, family, seed, minutes, families=unsw_nb15.HELD_OUT_FAMILIES
            )
            for family in unsw_nb15.HELD_OUT_FAMILIES
        ),
    ]
    return splits, feature_hashes


def seen_in_train(partition: np.ndarray, feature_hashes: np.ndarray) -> np.ndarray:
    """True for non-training flows whose exact feature vector occurs in training."""
    in_train = partition == TRAIN
    return ~in_train & np.isin(feature_hashes, feature_hashes[in_train])


def groups_cross_partitions(partition: np.ndarray, groups: np.ndarray) -> int:
    """Number of groups found in more than one of train, validation and test."""
    used = partition != EXCLUDED
    pairs = pd.DataFrame({"group": groups[used], "partition": partition[used]})
    return int((pairs.groupby("group")["partition"].nunique() > 1).sum())


def summarise(
    split: Split, frame: pd.DataFrame, seen: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flows per family and partition, and per-partition attack statistics.

    ``attacks_seen_in_train`` is the share of attack flows in a partition whose
    exact feature vector also occurs in training: the memorisation risk.
    """
    present = [p for p in PARTITIONS if p in set(split.partition)]
    counts = pd.crosstab(
        frame["family"].astype("string").to_numpy(),
        split.partition,
        rownames=["family"],
        colnames=["partition"],
    ).reindex(columns=present, fill_value=0)

    is_attack = frame["is_attack"].to_numpy()
    stats = {}
    for partition in present:
        rows = split.partition == partition
        attacks = rows & is_attack
        stats[partition] = {
            "flows": int(rows.sum()),
            "attack_share": float(is_attack[rows].mean()),
            "attacks_seen_in_train": float(seen[attacks].mean())
            if partition != TRAIN and attacks.any()
            else float("nan"),
        }
    table = pd.DataFrame.from_dict(stats, orient="index")
    table.index.name = "partition"
    return counts, table


def save(
    split: Split,
    frame: pd.DataFrame,
    seen: np.ndarray,
    out_dir: Path,
    source_sha256: str,
) -> None:
    keys = frame[list(MANIFEST_KEY)]
    if keys.duplicated().any():
        raise ValueError("(day, id) does not identify flows uniquely")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = keys.assign(
        partition=pd.Categorical(split.partition, categories=list(PARTITIONS)),
        seen_in_train=seen,
    )
    manifest.to_parquet(out_dir / f"{split.name}.parquet", index=False)
    metadata = {
        "name": split.name,
        "regime": split.regime,
        "params": split.params,
        "source_sha256": source_sha256,
        "rows": len(frame),
        "partition_sizes": {p: int((split.partition == p).sum()) for p in PARTITIONS},
    }
    (out_dir / f"{split.name}.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


@dataclass
class LoadedSplit:
    name: str
    partition: np.ndarray
    seen_in_train: np.ndarray
    metadata: dict[str, object]


def load(
    directory: Path, name: str, frame: pd.DataFrame, source_sha256: str | None = None
) -> LoadedSplit:
    """Load a saved split, aligned to ``frame``'s row order.

    When ``source_sha256`` is given, the split must have been built from that
    exact source file, so a split can never be applied to different data.
    """
    metadata = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    if source_sha256 is not None and metadata["source_sha256"] != source_sha256:
        raise ValueError(
            f"Split {name!r} was built from different source data; "
            "rebuild it with 'splits make'"
        )
    manifest = pd.read_parquet(directory / f"{name}.parquet")
    keys = frame[list(MANIFEST_KEY)].astype({"day": "string"})
    manifest = manifest.astype({"day": "string"})
    aligned = keys.merge(manifest, on=list(MANIFEST_KEY), how="left", validate="1:1")
    if aligned["partition"].isna().any() or len(manifest) != len(frame):
        raise ValueError(f"Split {name!r} does not match the loaded flows")
    return LoadedSplit(
        name=name,
        partition=aligned["partition"].astype(str).to_numpy(dtype=object),
        seen_in_train=aligned["seen_in_train"].to_numpy(dtype=bool),
        metadata=metadata,
    )


REGIME_DESCRIPTIONS: dict[str, str] = {
    "random": "Individual flows, stratified by label. **Prevents:** nothing. "
    "**Remains:** exact copies and whole attack campaigns span the partitions. "
    "Diagnostic baseline only.",
    "duplicate_grouped": "Identical flow-feature vectors kept in one partition. "
    "**Prevents:** exact copies of a test flow in training. **Remains:** attack "
    "campaigns span the partitions, so near-identical flows still leak.",
    "time_block": "Blocks of capture time kept together, stratified by the attack "
    "family dominating each block. **Prevents:** leakage between flows close in "
    "time. **Remains:** one campaign can contribute blocks to several partitions.",
    "day_forward": "Train and validate on Monday and Tuesday; test on Wednesday to "
    "Friday. **Prevents:** any use of later traffic. **Remains:** the test set is "
    "dominated by attack families never seen in training, so it measures shift "
    "and novelty together.",
    "leave_one_family_out": "One attack family withheld from training and "
    "validation; the test set holds benign test-block traffic and that family "
    "only. **Prevents:** any exposure to the held-out family's effective attacks. "
    "**Remains:** Attempted flows from the same tool stay in training as benign.",
}

UNSW_REGIME_DESCRIPTIONS: dict[str, str] = {
    **REGIME_DESCRIPTIONS,
    "random": "Individual records, stratified by family. **Prevents:** nothing. "
    "**Remains:** exact copies and whole attack campaigns span the partitions. "
    "Diagnostic baseline only.",
    "period_forward": "Train and validate on the January run; test on the February "
    "run. **Prevents:** any use of later traffic. **Remains:** every family recurs "
    "in both runs, so this measures change over time rather than novelty.",
    "leave_one_family_out": "One attack family withheld from training and "
    "validation; the test set holds normal test-block traffic and that family "
    "only. **Prevents:** any exposure to the held-out family.",
}


def render_summary(
    entries: list[tuple[Split, pd.DataFrame, pd.DataFrame]],
    source_sha256: str,
    descriptions: dict[str, str] = REGIME_DESCRIPTIONS,
) -> str:
    lines = [
        "# Evaluation splits",
        "",
        "Generated by `robustnids splits make`. Do not edit by hand.",
        "",
        f"- Source SHA-256: `{source_sha256}`",
        "- `attacks_seen_in_train`: share of a partition's attack flows whose exact "
        "feature vector also occurs in training.",
    ]
    for split, counts, stats in entries:
        lines += [
            "",
            f"## {split.name}",
            "",
            descriptions[split.regime],
            "",
            f"Parameters: `{json.dumps(split.params)}`",
            "",
            markdown_table(stats),
            "",
            markdown_table(counts),
        ]
    return "\n".join(lines) + "\n"
