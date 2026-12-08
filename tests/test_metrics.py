import numpy as np
import pytest

from robustnids.evaluation import metrics


@pytest.mark.parametrize("target", [0.01, 0.001, 0.2])
def test_threshold_never_exceeds_the_target_false_positive_rate(target) -> None:
    rng = np.random.default_rng(0)
    # Rounded scores create many ties, the hard case for a quantile threshold.
    benign = np.round(rng.beta(2, 5, 50_000), 3)

    threshold = metrics.threshold_for_fpr(benign, target)

    assert (benign > threshold).mean() <= target


def test_threshold_uses_the_allowed_false_positive_budget() -> None:
    benign = np.arange(1, 101) / 100  # 0.01 ... 1.00, no ties

    threshold = metrics.threshold_for_fpr(benign, 0.05)

    assert (benign > threshold).sum() == 5


def test_tiny_target_flags_no_benign_flow() -> None:
    benign = np.array([0.1, 0.2, 0.9])

    threshold = metrics.threshold_for_fpr(benign, 0.01)

    assert not (benign > threshold).any()


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_threshold_rejects_impossible_targets(bad) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        metrics.threshold_for_fpr(np.array([0.5]), bad)


def test_operating_points_ignore_validation_attacks() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.99, 0.98])
    is_attack = np.array([False, False, False, True, True])

    thresholds = metrics.operating_points(scores, is_attack, target_fprs=(0.4,))

    # One of three benign flows may be flagged: threshold sits at the second highest.
    assert thresholds[0.4] == 0.2


def test_binary_metrics_on_a_hand_checked_example() -> None:
    is_attack = np.array([True, True, True, False, False, False, False])
    scores = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.0])

    result = metrics.binary_metrics(is_attack, scores, threshold=0.5)

    assert (result["true_positives"], result["false_negatives"]) == (2, 1)
    assert (result["false_positives"], result["true_negatives"]) == (1, 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["false_positive_rate"] == pytest.approx(0.25)
    assert result["false_positives_per_10k_benign"] == pytest.approx(2500)


def test_metrics_stay_defined_when_a_class_is_missing() -> None:
    is_attack = np.zeros(4, dtype=bool)
    scores = np.array([0.1, 0.2, 0.3, 0.4])

    ranking = metrics.ranking_metrics(is_attack, scores)
    binary = metrics.binary_metrics(is_attack, scores, threshold=0.25)

    assert np.isnan(ranking["roc_auc"]) and np.isnan(ranking["pr_auc"])
    assert np.isnan(binary["recall"]) and np.isnan(binary["mcc"])


def test_ranking_metrics_require_probabilities() -> None:
    with pytest.raises(ValueError, match="probabilities"):
        metrics.ranking_metrics(np.array([True, False]), np.array([2.0, -1.0]))


def test_family_recall_counts_each_family_separately() -> None:
    families = np.array(["dos", "dos", "port_scan", "benign"])
    is_attack = np.array([True, True, True, False])
    flagged = np.array([True, False, True, True])

    result = metrics.family_recall(families, is_attack, flagged)

    assert {k: v for k, v in result["dos"].items() if "recall_" not in k} == {
        "flows": 2,
        "detected": 1,
        "recall": 0.5,
    }
    assert result["port_scan"]["recall"] == 1.0
    assert result["port_scan"]["recall_low"] < 1.0 == result["port_scan"]["recall_high"]


def test_evaluate_reports_the_unseen_vector_subset_separately() -> None:
    is_attack = np.array([True, True, False, False])
    scores = np.array([0.9, 0.2, 0.1, 0.3])
    families = np.array(["dos", "dos", "benign", "benign"])
    seen = np.array([True, False, False, False])

    result = metrics.evaluate(is_attack, scores, families, {0.5: 0.5}, seen)

    assert result["all"]["ranking"]["flows"] == 4
    unseen = result["unseen_vectors"]
    assert unseen["ranking"]["flows"] == 3
    # The memorised attack (0.9) is excluded, so the remaining attack is missed.
    assert unseen["operating_points"]["fpr_0.5"]["recall"] == 0.0
    assert result["all"]["operating_points"]["fpr_0.5"]["recall"] == 0.5


def test_wilson_interval_matches_a_published_value_and_handles_extremes() -> None:
    # Hand-computed from the Wilson formula: 81 of 263 gives [0.2553, 0.3662].
    low, high = metrics.wilson_interval(81, 263)
    assert (low, high) == (
        pytest.approx(0.2553, abs=1e-3),
        pytest.approx(0.3662, abs=1e-3),
    )

    low, high = metrics.wilson_interval(18, 18)
    assert 0.8 < low < 1.0 and high == pytest.approx(1.0)
    assert np.isnan(metrics.wilson_interval(0, 0)[0])


def test_by_day_separates_false_alarms_from_detection_per_day() -> None:
    days = np.array(["wednesday", "wednesday", "thursday", "thursday", "thursday"])
    is_attack = np.array([False, True, False, False, True])
    scores = np.array([0.9, 0.9, 0.1, 0.9, 0.2])

    result = metrics.by_day(days, is_attack, scores, {0.01: 0.5})

    assert list(result) == ["wednesday", "thursday"]
    wednesday = result["wednesday"]["operating_points"]["fpr_0.01"]
    thursday = result["thursday"]["operating_points"]["fpr_0.01"]
    assert (wednesday["false_positive_rate"], wednesday["recall"]) == (1.0, 1.0)
    assert (thursday["false_positive_rate"], thursday["recall"]) == (0.5, 0.0)


def test_calibration_fixes_overconfident_scores() -> None:
    rng = np.random.default_rng(0)
    is_attack = rng.random(20_000) < 0.1
    # Overconfident: attacks score 0.9 to 1, benign flows 0.4 to 0.95.
    scores = np.where(
        is_attack, rng.uniform(0.9, 1.0, 20_000), rng.uniform(0.4, 0.95, 20_000)
    )
    result = metrics.calibration(
        scores[:10_000], is_attack[:10_000], scores[10_000:], is_attack[10_000:]
    )
    assert result["method"] == "isotonic"
    assert result["test_brier_calibrated"] < result["test_brier_raw"] / 2
