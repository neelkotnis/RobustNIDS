"""Constrained evasion attacks against trained detectors (docs/THREAT_MODEL.md).

For every malicious test flow, every (dilation, padding) pair on the budget grid
is applied where the eligibility rules allow it, checked by the constraint
validator, and scored. With two parameters the grid search is exhaustive, so
within the grid it is the strongest attacker the threat model permits, and it
needs only the model's scores, which suits tree ensembles as well as networks.

A flow is detected when its score exceeds the frozen threshold. It evades a
budget when at least one allowed pair within that budget scores at or below the
threshold.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from robustnids.adversarial import perturb
from robustnids.adversarial.constraints import satisfies_constraints
from robustnids.data.audit import markdown_table
from robustnids.data.labels import EVALUATED_FAMILIES
from robustnids.experiments import runner
from robustnids.experiments.config import ExperimentConfig
from robustnids.features.preprocess import feature_columns
from robustnids.splits import TEST, LoadedSplit

logger = logging.getLogger(__name__)

# Section 7 of the threat model; cost order is dilation first, then padding.
DILATIONS: tuple[float, ...] = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)
PADDINGS: tuple[int, ...] = (0, 8, 16, 32, 64, 128, 256, 512, 1024)


def score_grid(
    model: object, flows: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray, int]:
    """Scores of every flow under every grid pair; NaN where not allowed.

    Returns an array of shape (flows, dilations, paddings) and the number of
    perturbed flows that failed the constraint validator (excluded, and
    expected to be zero).
    """
    scores = np.full((len(flows), len(DILATIONS), len(PADDINGS)), np.nan)
    scores[:, 0, 0] = model.predict_proba(flows[columns])[:, 1]
    invalid = 0
    for i, dilation in enumerate(DILATIONS):
        for j, padding in enumerate(PADDINGS):
            if i == 0 and j == 0:
                continue
            perturbed, applied = perturb.apply(
                flows, perturb.Perturbation(dilation, padding)
            )
            if not applied.any():
                continue
            changed = perturbed.loc[applied]
            valid = satisfies_constraints(changed)
            invalid += int((~valid).sum())
            rows = np.flatnonzero(applied)[valid]
            if rows.size:
                scores[rows, i, j] = model.predict_proba(changed.loc[valid, columns])[
                    :, 1
                ]
    return scores, invalid


def budget_minimum(scores: np.ndarray) -> np.ndarray:
    """Lowest score reachable within each budget (dilation <= k, padding <= p)."""
    lowest = np.where(np.isnan(scores), np.inf, scores)
    lowest = np.minimum.accumulate(lowest, axis=1)
    return np.minimum.accumulate(lowest, axis=2)


def _robust_recall(lowest: np.ndarray, threshold: float) -> list[list[float]]:
    """Share of flows still detected under each budget, as a nested list."""
    if lowest.shape[0] == 0:
        return np.full(lowest.shape[1:], np.nan).tolist()
    return (lowest > threshold).mean(axis=0).tolist()


def _cheapest(scores: np.ndarray, threshold: float) -> dict[str, float | None]:
    """Median cheapest evading pair among flows that were detected but evade.

    Pairs are ordered by dilation, then padding: slowing an attack costs it
    throughput, while padding costs only bytes.
    """
    if len(scores) == 0:
        return {"evaded": 0, "median_dilation": None, "median_padding": None}
    detected = scores[:, 0, 0] > threshold
    evading = (
        np.where(np.isnan(scores), False, scores <= threshold) & detected[:, None, None]
    )
    flat = evading.reshape(len(scores), -1)
    evaded = flat.any(axis=1)
    if not evaded.any():
        return {"evaded": 0, "median_dilation": None, "median_padding": None}
    first = flat[evaded].argmax(axis=1)
    dilations = np.asarray(DILATIONS)[first // len(PADDINGS)]
    paddings = np.asarray(PADDINGS)[first % len(PADDINGS)]
    return {
        "evaded": int(evaded.sum()),
        "median_dilation": float(np.median(dilations)),
        "median_padding": float(np.median(paddings)),
    }


def _campaign(scores: np.ndarray, threshold: float) -> dict[str, object]:
    """The single grid pair that evades the most flows when applied to all.

    A flow the pair cannot be applied to keeps its original score.
    """
    original = scores[:, 0, 0]
    applied = np.where(np.isnan(scores), original[:, None, None], scores)
    still_detected = (applied > threshold).mean(axis=0)
    i, j = np.unravel_index(np.argmin(still_detected), still_detected.shape)
    return {
        "dilation": DILATIONS[i],
        "padding": PADDINGS[j],
        "robust_recall": float(still_detected[i, j]),
    }


def summarise_attack(
    scores: np.ndarray, families: np.ndarray, thresholds: dict[str, float]
) -> dict[str, object]:
    """Robust recall, cheapest evasions and campaign settings per family."""
    lowest = budget_minimum(scores)
    reachable = ~np.isnan(scores).reshape(len(scores), -1)[:, 1:].all(axis=1)
    groups = {"all": np.ones(len(scores), dtype=bool)}
    groups |= {family: families == family for family in EVALUATED_FAMILIES}
    result: dict[str, object] = {
        "flows": {name: int(mask.sum()) for name, mask in groups.items()},
        "reach": {
            name: float(reachable[mask].mean()) if mask.any() else None
            for name, mask in groups.items()
        },
    }
    for name, threshold in thresholds.items():
        result[name] = {
            group: {
                "robust_recall": _robust_recall(lowest[mask], threshold),
                "cheapest": _cheapest(scores[mask], threshold),
                "campaign": _campaign(scores[mask], threshold) if mask.any() else None,
            }
            for group, mask in groups.items()
        }
    return result


def attack_test_flows(
    model: object,
    config: ExperimentConfig,
    frame: pd.DataFrame,
    split: LoadedSplit,
    thresholds: dict[str, float],
) -> dict[str, object]:
    """Attack every malicious test flow of a trained model at frozen thresholds.

    The attacker queries the model it is attacking, so against a defended model
    this is the adaptive re-attack of docs/DEFENCES.md.
    """
    targets = (split.partition == TEST) & frame["is_attack"].to_numpy()
    flows = frame.loc[targets]
    started = time.perf_counter()
    scores, invalid = score_grid(
        model, flows, list(feature_columns(config.feature_set))
    )
    if invalid:
        logger.warning("%d perturbed flows failed the validator", invalid)
    return {
        "grid": {"dilations": list(DILATIONS), "paddings": list(PADDINGS)},
        "invalid_perturbations": invalid,
        "attack_seconds": time.perf_counter() - started,
        **summarise_attack(scores, flows["family"].astype(str).to_numpy(), thresholds),
    }


def _cell(records: list[dict], model: str, value) -> str:
    return runner.mean_std([value(r) for r in records if r["model"] == model])


def _at(record: dict, fpr: str, group: str, k: float, p: int) -> float | None:
    curve = record["attack"][fpr][group]["robust_recall"]
    value = curve[DILATIONS.index(k)][PADDINGS.index(p)]
    return None if value is None else float(value)


BUDGETS = (
    ("no attack", 1.0, 0),
    ("dilation 2", 2.0, 0),
    ("dilation 10", 10.0, 0),
    ("padding 64 B", 1.0, 64),
    ("padding 1024 B", 1.0, 1024),
    ("dilation 2 + padding 256 B", 2.0, 256),
    ("full budget", 10.0, 1024),
)


def render_summary(config: ExperimentConfig, records: list[dict]) -> str:
    """Robust recall by budget, per model and family, with reach and validity."""
    fprs = [f"fpr_{fpr:g}" for fpr in config.target_fprs]
    commits = sorted({r["environment"]["git"]["commit"] for r in records})
    dirty = any(r["environment"]["git"]["dirty"] for r in records)
    invalid = sum(r["attack"]["invalid_perturbations"] for r in records)
    lines = [
        f"# {config.id}: {config.title}",
        "",
        "Generated by `robustnids adversarial attack`. Do not edit by hand.",
        "",
        f"- Research question: {config.research_question}; threat model: "
        "docs/THREAT_MODEL.md",
        f"- Split: {', '.join(config.splits)}; seeds: "
        f"{', '.join(str(s) for s in config.seeds)}; feature set: "
        f"`{config.feature_set}`; defence: `{config.defence}`",
        f"- Grid: dilation {', '.join(f'{k:g}' for k in DILATIONS)}; padding "
        f"{', '.join(str(p) for p in PADDINGS)} bytes",
        f"- Perturbed flows failing the constraint validator: {invalid}",
        "- Cells show the mean ± standard deviation across seeds of robust recall: "
        "the share of malicious test flows still detected after the attacker's "
        "best move within the budget.",
        f"- Commit: {', '.join(f'`{c}`' for c in commits)}"
        + (" (**uncommitted changes present**)" if dirty else ""),
        f"- Source SHA-256: `{records[0]['source_sha256'] if records else ''}`",
    ]
    for fpr in fprs:
        table = pd.DataFrame(
            {
                name: {
                    model: _cell(
                        records,
                        model,
                        lambda r, k=k, p=p, fpr=fpr: _at(r, fpr, "all", k, p),
                    )
                    for model in config.models
                }
                for name, k, p in BUDGETS
            }
        )
        table.index.name = "model"
        lines += [
            "",
            f"## Robust recall at {fpr}, all attack families",
            "",
            markdown_table(table),
        ]
    primary = fprs[0]
    families = [
        f
        for f in EVALUATED_FAMILIES
        if records and records[0]["attack"]["flows"].get(f, 0) > 0
    ]
    for label, k, p in (("no attack", 1.0, 0), ("full budget", 10.0, 1024)):
        table = pd.DataFrame(
            {
                family: {
                    model: _cell(
                        records,
                        model,
                        lambda r, f=family, k=k, p=p: _at(r, primary, f, k, p),
                    )
                    for model in config.models
                }
                for family in families
            }
        )
        table.index.name = "model"
        lines += [
            "",
            f"## Robust recall at {primary} per family, {label}",
            "",
            markdown_table(table),
        ]
    table = pd.DataFrame(
        {
            family: {
                model: _cell(
                    records,
                    model,
                    lambda r, f=family: r["attack"][primary][f]["campaign"][
                        "robust_recall"
                    ],
                )
                for model in config.models
            }
            for family in families
        }
    )
    table.index.name = "model"
    lines += [
        "",
        f"## One setting per family (campaign variant), robust recall at {primary}",
        "",
        "The single grid pair that evades the most flows of the family when "
        "applied to all of them; flows it cannot be applied to keep their score.",
        "",
        markdown_table(table),
    ]
    reach = pd.DataFrame(
        {
            family: {
                "reach": runner.mean_std(
                    [r["attack"]["reach"][family] for r in records]
                )
            }
            for family in ["all", *families]
        }
    ).T
    reach.index.name = "family"
    lines += [
        "",
        "## Reach",
        "",
        "Share of malicious test flows that at least one grid pair may perturb. "
        "A flow out of reach keeps its score under every budget.",
        "",
        markdown_table(reach),
    ]
    return "\n".join(lines) + "\n"
