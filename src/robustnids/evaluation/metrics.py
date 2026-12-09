"""Detection metrics at operating points fixed on validation data.

An intrusion detector is judged by how many attacks it catches at a false-alarm
rate an analyst can tolerate. Alert thresholds are therefore chosen on
*validation* benign traffic to hit a target false-positive rate (1% and 0.1%),
frozen, and only then applied to the test set. Test data never influences a
threshold.

A flow is flagged as an attack when its score is strictly greater than the
threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

DEFAULT_TARGET_FPRS: tuple[float, ...] = (0.01, 0.001)


def threshold_for_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold flagging at most ``target_fpr`` of these benign scores.

    With ``n`` benign flows, at most ``floor(target_fpr * n)`` may score above
    the threshold. Ties are handled conservatively: tied scores are either all
    flagged or all passed, so the realised rate never exceeds the target.
    """
    if not 0 < target_fpr < 1:
        raise ValueError(f"target_fpr must be between 0 and 1, got {target_fpr}")
    scores = np.asarray(benign_scores, dtype=float)
    if scores.size == 0:
        raise ValueError("No benign scores to set a threshold from")
    allowed = int(np.floor(target_fpr * scores.size))
    return float(np.sort(scores)[::-1][allowed])


def operating_points(
    validation_scores: np.ndarray,
    validation_is_attack: np.ndarray,
    target_fprs: tuple[float, ...] = DEFAULT_TARGET_FPRS,
) -> dict[float, float]:
    """Thresholds per target false-positive rate, from validation benign flows."""
    benign = np.asarray(validation_scores)[~np.asarray(validation_is_attack, bool)]
    return {fpr: threshold_for_fpr(benign, fpr) for fpr in target_fprs}


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def binary_metrics(
    is_attack: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """Confusion counts and rates at one threshold."""
    y_true = np.asarray(is_attack, dtype=bool)
    y_pred = np.asarray(scores) > threshold
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    fpr = _ratio(fp, fp + tn)
    both_classes = y_true.any() and not y_true.all()
    return {
        "threshold": float(threshold),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "recall": recall,
        "precision": precision,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": fpr,
        "false_positives_per_10k_benign": fpr * 10_000,
        "mcc": float(matthews_corrcoef(y_true, y_pred))
        if both_classes
        else float("nan"),
    }


def ranking_metrics(is_attack: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free quality of the scores.

    PR-AUC depends on attack prevalence, so prevalence is reported with it and
    PR-AUC should not be compared across test sets with different prevalence.
    """
    y_true = np.asarray(is_attack, dtype=bool)
    probabilities = np.asarray(scores, dtype=float)
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Scores must be probabilities in [0, 1]")
    both_classes = y_true.any() and not y_true.all()
    return {
        "flows": int(y_true.size),
        "attacks": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, probabilities))
        if both_classes
        else float("nan"),
        "pr_auc": float(average_precision_score(y_true, probabilities))
        if both_classes
        else float("nan"),
        "brier": float(np.mean((probabilities - y_true) ** 2)),
    }


def calibration(
    validation_scores: np.ndarray,
    validation_is_attack: np.ndarray,
    test_scores: np.ndarray,
    test_is_attack: np.ndarray,
) -> dict[str, object]:
    """Brier score on test before and after isotonic calibration on validation.

    Isotonic regression is monotone, so calibrated scores rank flows as the raw
    scores do and thresholds on either give the same alerts (apart from ties
    the calibration creates); calibration changes what a score means, not
    which flows are flagged.
    """
    targets = np.asarray(test_is_attack, dtype=float)
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(validation_scores, np.asarray(validation_is_attack, dtype=float))
    calibrated = calibrator.predict(test_scores)
    return {
        "method": "isotonic",
        "fitted_on": "validation",
        "test_brier_raw": float(np.mean((test_scores - targets) ** 2)),
        "test_brier_calibrated": float(np.mean((calibrated - targets) ** 2)),
    }


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """95% Wilson score interval for a proportion such as recall.

    Unlike the normal approximation it stays inside [0, 1] and remains sensible
    for small samples, e.g. 18 of 18 web-attack flows detected.
    """
    if trials == 0:
        return float("nan"), float("nan")
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half_width = (
        z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    )
    return float(centre - half_width), float(centre + half_width)


def family_recall(
    families: np.ndarray, is_attack: np.ndarray, flagged: np.ndarray
) -> dict[str, dict[str, float]]:
    """Recall per attack family, with a 95% Wilson interval."""
    families = np.asarray(families).astype(str)
    attack = np.asarray(is_attack, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    result = {}
    for family in sorted(set(families[attack])):
        rows = attack & (families == family)
        flows, detected = int(rows.sum()), int(flagged[rows].sum())
        low, high = wilson_interval(detected, flows)
        result[family] = {
            "flows": flows,
            "detected": detected,
            "recall": detected / flows,
            "recall_low": low,
            "recall_high": high,
        }
    return result


def by_day(
    days: np.ndarray,
    is_attack: np.ndarray,
    scores: np.ndarray,
    thresholds: dict[float, float],
) -> dict[str, dict[str, object]]:
    """False-positive rate and recall per capture day at each frozen threshold.

    On a day-forward split this shows whether false alarms grow on later days
    (benign drift) separately from how well attacks are caught.
    """
    days = np.asarray(days).astype(str)
    result = {}
    for day in dict.fromkeys(days):  # preserves capture order
        rows = days == day
        y, s = np.asarray(is_attack)[rows], np.asarray(scores)[rows]
        result[day] = {
            "flows": int(rows.sum()),
            "attacks": int(y.sum()),
            "operating_points": {
                f"fpr_{target:g}": {
                    "false_positive_rate": _ratio(
                        int((~y & (s > threshold)).sum()), int((~y).sum())
                    ),
                    "recall": _ratio(int((y & (s > threshold)).sum()), int(y.sum())),
                }
                for target, threshold in thresholds.items()
            },
        }
    return result


def evaluate(
    is_attack: np.ndarray,
    scores: np.ndarray,
    families: np.ndarray,
    thresholds: dict[float, float],
    seen_in_train: np.ndarray | None = None,
    days: np.ndarray | None = None,
) -> dict[str, object]:
    """All metrics on a test set, again on flows unseen in training, and per day.

    ``unseen_vectors`` keeps only test flows whose exact feature vector never
    occurs in training, separating generalisation from memorisation.
    """
    subsets = {"all": np.ones(len(scores), dtype=bool)}
    if seen_in_train is not None:
        subsets["unseen_vectors"] = ~np.asarray(seen_in_train, dtype=bool)

    results: dict[str, object] = {}
    for name, rows in subsets.items():
        y, s, f = (
            np.asarray(is_attack)[rows],
            np.asarray(scores)[rows],
            np.asarray(families)[rows],
        )
        results[name] = {
            "ranking": ranking_metrics(y, s),
            "operating_points": {
                f"fpr_{target:g}": {
                    **binary_metrics(y, s, threshold),
                    "families": family_recall(f, y, s > threshold),
                }
                for target, threshold in thresholds.items()
            },
        }
    if days is not None:
        results["by_day"] = by_day(days, is_attack, scores, thresholds)
    return results
