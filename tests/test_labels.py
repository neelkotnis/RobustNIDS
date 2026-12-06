import pandas as pd
import pytest

from robustnids.data import labels


def _frame(rows: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["label", "attempted_category"])


def test_effective_attacks_map_to_their_family() -> None:
    result = labels.add_targets(
        _frame([("DoS Hulk", -1), ("SSH-Patator", -1), ("BENIGN", -1)])
    )

    assert list(result["family"]) == ["dos", "brute_force", "benign"]
    assert list(result["is_attack"]) == [True, True, False]


def test_attempted_flows_are_benign_but_keep_their_source_family() -> None:
    result = labels.add_targets(_frame([("Web Attack - XSS - Attempted", 0)]))

    row = result.iloc[0]
    assert row["attempted"]
    assert row["family"] == "benign"
    assert not row["is_attack"]
    assert row["source_family"] == "web_attack"


def test_both_port_scan_labels_share_one_family() -> None:
    result = labels.add_targets(
        _frame([("Portscan", -1), ("Infiltration - Portscan", -1)])
    )

    assert set(result["family"]) == {"port_scan"}


def test_unknown_labels_are_rejected() -> None:
    with pytest.raises(labels.UnknownLabelError, match="Ransomware"):
        labels.add_targets(_frame([("Ransomware", -1)]))


def test_attempted_suffix_must_agree_with_the_category_column() -> None:
    with pytest.raises(labels.UnknownLabelError, match="disagree"):
        labels.add_targets(_frame([("DoS Hulk", 3)]))


def test_input_frame_is_not_modified() -> None:
    frame = _frame([("DDoS", -1)])

    labels.add_targets(frame)

    assert list(frame.columns) == ["label", "attempted_category"]


def test_every_family_is_either_evaluated_or_descriptive() -> None:
    attack_families = set(labels.FAMILY_BY_LABEL.values()) - {labels.BENIGN_FAMILY}

    assert attack_families == set(labels.EVALUATED_FAMILIES) | set(
        labels.DESCRIPTIVE_ONLY_FAMILIES
    )
    assert not set(labels.EVALUATED_FAMILIES) & set(labels.DESCRIPTIVE_ONLY_FAMILIES)
