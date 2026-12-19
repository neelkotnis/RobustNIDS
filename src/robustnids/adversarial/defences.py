"""Training-time defences against the constrained evasion attacks.

See docs/DEFENCES.md. Two defences add perturbed copies of malicious training
flows to the training data and retrain from scratch:

- **Adversarial training** (D1) trains the model as usual, attacks the training
  attacks with the threat model's grid search, and adds, for each flow, the
  allowed perturbation the model scores lowest: the one the attacker would pick.
- **Perturbation augmentation** (D2) adds, for each flow, one allowed
  perturbation drawn uniformly at random, without querying a model.

Both use the same flows: at most ``FLOWS_PER_FAMILY`` malicious training flows
per family, sampled with the run's seed, so the two differ only in how the
perturbation is chosen.

Two controls for augmentation (decision 0012) add the same number of copies of
the same flows, so that a difference from augmentation is due to the
perturbations themselves rather than to more attack flows:

- **Duplication** adds each flow augmentation would perturb, unchanged.
- **Jitter** adds each flow with the same feature changes as its augmented copy,
  each with a random sign: the same amount of change, in no physically
  meaningful direction. Jittered flows are not valid attacks and are not
  checked by the constraint validator. Only the training partition is ever perturbed for
training; validation and test flows are not, and thresholds are still chosen on
validation benign flows. Every added flow passes the constraint validator.

Feature hardening (D3) is the ``invariant`` feature set and calibration with
abstention (D4) is reported for every run, so neither needs code here.
"""

from __future__ import annotations

import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

from robustnids.adversarial import attack, perturb
from robustnids.adversarial.constraints import satisfies_constraints
from robustnids.experiments import runner
from robustnids.experiments.config import ExperimentConfig
from robustnids.features.preprocess import feature_columns
from robustnids.splits import TRAIN, LoadedSplit

logger = logging.getLogger(__name__)

FLOWS_PER_FAMILY = 20_000

# Every grid pair except the identity, in the grid's cost order.
PAIRS: tuple[perturb.Perturbation, ...] = tuple(
    perturb.Perturbation(k, p)
    for k in attack.DILATIONS
    for p in attack.PADDINGS
    if (k, p) != (1.0, 0)
)


def training_attacks(
    frame: pd.DataFrame, split: LoadedSplit, seed: int, cap: int = FLOWS_PER_FAMILY
) -> pd.DataFrame:
    """Malicious training flows, at most ``cap`` per family, in frame order."""
    candidates = (split.partition == TRAIN) & frame["is_attack"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = []
    families = frame.loc[candidates, "family"].astype(str)
    for family in sorted(families.unique()):
        rows = np.flatnonzero(candidates)[(families == family).to_numpy()]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        chosen.append(rows)
    rows = np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)
    return frame.iloc[rows]


def allowed_pairs(flows: pd.DataFrame) -> np.ndarray:
    """Boolean matrix (flows, PAIRS): which pairs each flow may receive."""
    return np.column_stack([perturb.allowed(flows, pair) for pair in PAIRS])


def random_choices(allowed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One allowed pair index per flow, uniformly at random; -1 if none."""
    keys = np.where(allowed, rng.random(allowed.shape), -1.0)
    choices = keys.argmax(axis=1)
    return np.where(allowed.any(axis=1), choices, -1)


def worst_case_choices(
    model: object, flows: pd.DataFrame, columns: list[str]
) -> np.ndarray:
    """The allowed pair the model scores lowest per flow; -1 if none.

    Ties go to the cheaper pair (dilation first, then padding).
    """
    scores, _ = attack.score_grid(model, flows, columns)
    flat = scores.reshape(len(flows), -1)[:, 1:]  # drop the identity
    reachable = ~np.isnan(flat).all(axis=1)
    choices = np.where(reachable, np.nan_to_num(flat, nan=np.inf).argmin(axis=1), -1)
    return choices


def apply_choices(
    flows: pd.DataFrame, choices: np.ndarray
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Perturb each flow with its chosen pair and keep the valid results.

    Returns the perturbed flows and counts: flows with no allowed pair,
    perturbed flows rejected by the validator (expected zero) and flows
    added, with the number of flows per chosen pair.
    """
    parts = []
    invalid = 0
    per_pair: Counter[str] = Counter()
    for index in np.unique(choices[choices >= 0]):
        pair = PAIRS[index]
        perturbed, applied = perturb.apply(flows.iloc[choices == index], pair)
        perturbed = perturbed.loc[applied]
        valid = satisfies_constraints(perturbed)
        invalid += int((~valid).sum())
        parts.append(perturbed.loc[valid])
        per_pair[f"{pair.dilation:g}x_{pair.padding:g}B"] = int(valid.sum())
    added = pd.concat(parts) if parts else flows.iloc[:0]
    return added, {
        "unreachable": int((choices < 0).sum()),
        "invalid_perturbations": invalid,
        "added": len(added),
        "pairs": dict(per_pair.most_common()),
    }


def duplicated(
    flows: pd.DataFrame, choices: np.ndarray
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Unchanged copies of the flows that augmentation would perturb."""
    added = flows.iloc[np.flatnonzero(choices >= 0)]
    return added, {"unreachable": int((choices < 0).sum()), "added": len(added)}


def jittered(
    flows: pd.DataFrame,
    choices: np.ndarray,
    columns: list[str],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Copies changed by the augmented copies' amounts, each with a random sign.

    For each flow and feature, the change ``augmented - original`` is applied
    with a sign drawn at random. Features that cannot be negative stay at zero
    or above.
    """
    augmented, counts = apply_choices(flows, choices)
    original = flows.loc[augmented.index, columns].to_numpy(dtype=float)
    change = augmented[columns].to_numpy(dtype=float) - original
    signs = rng.choice(np.array([-1.0, 1.0]), size=change.shape)
    values = original + signs * change
    values = np.where(original >= 0, np.maximum(values, 0.0), values)
    added = augmented.copy()
    added[columns] = values
    return added, {
        "unreachable": counts["unreachable"],
        "added": len(added),
        "features_changed": int((change != 0).any(axis=0).sum()),
    }


def train(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    frame: pd.DataFrame,
    split: LoadedSplit,
) -> tuple[dict[str, object], object]:
    """Train and evaluate with the configured defence, recording what it did."""
    if config.defence == "none":
        record, model = runner.train_and_evaluate(
            config, model_name, seed, frame, split
        )
        record["defence"] = {"name": "none"}
        return record, model

    started = time.perf_counter()
    flows = training_attacks(frame, split, seed)
    details: dict[str, object] = {"name": config.defence}
    if config.defence in ("augmentation", "duplication", "jitter"):
        # The controls draw exactly the choices augmentation draws (decision 0012).
        choices = random_choices(allowed_pairs(flows), np.random.default_rng(seed))
    elif config.defence == "adversarial_training":
        base_record, base = runner.train_and_evaluate(
            config, model_name, seed, frame, split
        )
        details["base"] = {
            "fit_seconds": base_record["timing"]["fit_seconds"],
            "test_recall": {
                name: point["recall"]
                for name, point in base_record["test"]["all"][
                    "operating_points"
                ].items()
            },
        }
        columns = list(feature_columns(config.feature_set))
        choices = worst_case_choices(base, flows, columns)
    else:
        raise ValueError(f"Unknown defence {config.defence!r}")
    if config.defence == "duplication":
        extra, counts = duplicated(flows, choices)
    elif config.defence == "jitter":
        columns = list(feature_columns(config.feature_set))
        extra, counts = jittered(
            flows, choices, columns, np.random.default_rng([seed, 1])
        )
    else:
        extra, counts = apply_choices(flows, choices)
    if counts.get("invalid_perturbations"):
        logger.warning(
            "%d perturbed training flows failed the validator and were dropped",
            counts["invalid_perturbations"],
        )
    if not counts["added"]:
        logger.warning("The %s defence added no training flows", config.defence)
    details |= {
        "flows_per_family_cap": FLOWS_PER_FAMILY,
        "source_flows": flows["family"].astype(str).value_counts().to_dict(),
        **counts,
        "preparation_seconds": time.perf_counter() - started,
    }
    record, model = runner.train_and_evaluate(
        config, model_name, seed, frame, split, extra_training=extra
    )
    record["defence"] = details
    return record, model


def run(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    frame: pd.DataFrame,
    split: LoadedSplit,
) -> dict[str, object]:
    """One run of ``experiment run``: train with the defence and evaluate."""
    return train(config, model_name, seed, frame, split)[0]


def run_attack(
    config: ExperimentConfig,
    model_name: str,
    seed: int,
    frame: pd.DataFrame,
    split: LoadedSplit,
) -> dict[str, object]:
    """One run of ``adversarial attack``: train, evaluate, then attack."""
    record, model = train(config, model_name, seed, frame, split)
    record["attack"] = attack.attack_test_flows(
        model, config, frame, split, record["thresholds"]
    )
    return record
