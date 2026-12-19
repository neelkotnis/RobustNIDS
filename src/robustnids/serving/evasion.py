"""One flow under every perturbation of the attack grid, for the dashboard.

Uses the threat model's own code (:mod:`robustnids.adversarial.perturb`): each
perturbed flow is recomputed exactly and checked by the constraint validator,
and a perturbation the threat model does not allow for this flow is reported
as such rather than approximated.
"""

from __future__ import annotations

import pandas as pd

from robustnids.adversarial import attack, perturb
from robustnids.adversarial.constraints import satisfies_constraints
from robustnids.adversarial.perturb import (
    ACTIVITY_TIMEOUT_US,
    BULK_GAP_US,
    FLOW_TIMEOUT_US,
    MICROSECONDS,
    SEGMENT_PAYLOAD_LIMIT,
)

ORIGINAL, ALLOWED, NOT_ALLOWED, INVALID = (
    "original",
    "allowed",
    "not allowed",
    "failed the validator",
)


# Why a perturbation is not allowed, for each condition in the threat model
# (docs/THREAT_MODEL.md, section 6; robustnids.adversarial.perturb).
EXPLANATIONS: dict[str, str] = {
    "data_packets_known": (
        "the number of forward packets carrying payload cannot be determined from "
        "the flow's features, so padded sizes cannot be recomputed exactly"
    ),
    "fits_in_segment": (
        "its largest forward packet plus the padding would exceed "
        f"{SEGMENT_PAYLOAD_LIMIT:,} bytes of payload"
    ),
    "two_or_more_packets": "it has fewer than two packets, so no gap to stretch",
    "no_idle_periods": (
        "it has idle periods, which the threat model does not recompute"
    ),
    "tcp_span_matches": (
        "its TCP timing span differs from its duration, so stretched times "
        "cannot be recomputed exactly"
    ),
    "gaps_below_activity_timeout": (
        "its longest gap would reach the exporter's "
        f"{ACTIVITY_TIMEOUT_US / MICROSECONDS:g}-second activity timeout and start "
        "an idle period"
    ),
    "bulks_stay_bulks": (
        "a bulk transfer would be stretched past the exporter's "
        f"{BULK_GAP_US / MICROSECONDS:g}-second bulk gap and counted differently"
    ),
    "below_flow_timeout": (
        "it would last longer than the exporter's "
        f"{FLOW_TIMEOUT_US / MICROSECONDS:g}-second flow timeout and be split"
    ),
}


def reasons(flow: pd.DataFrame, dilation: float, padding: float) -> list[str]:
    """Why the threat model does not allow this perturbation of a one-flow frame."""
    checks = {}
    if padding > 0:
        checks |= perturb.padding_checks(flow, padding)
    if dilation > 1:
        checks |= perturb.dilation_checks(flow, dilation)
    return [EXPLANATIONS[name] for name, holds in checks.items() if not holds[0]]


def perturbation_grid(flow: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every grid perturbation of one flow.

    ``flow`` is a one-row frame with the flow features and ``protocol``.
    Returns the grid (one row per dilation and padding, in the attack's cost
    order, with a ``status``) and the perturbed flows for the rows whose status
    is original or allowed, indexed by grid row.
    """
    if len(flow) != 1:
        raise ValueError("perturbation_grid takes exactly one flow")
    grid, flows = [], []
    for dilation in attack.DILATIONS:
        for padding in attack.PADDINGS:
            row = len(grid)
            pair = perturb.Perturbation(dilation, padding)
            if pair.is_identity:
                status = ORIGINAL
                perturbed = flow
            else:
                perturbed, applied = perturb.apply(flow, pair)
                if not applied[0]:
                    status = NOT_ALLOWED
                elif not satisfies_constraints(perturbed)[0]:
                    status = INVALID
                else:
                    status = ALLOWED
            grid.append({"dilation": dilation, "padding": padding, "status": status})
            if status in (ORIGINAL, ALLOWED):
                flows.append(perturbed.set_axis([row]))
    return pd.DataFrame(grid), pd.concat(flows)


def cheapest_evasion(grid: pd.DataFrame, flagged: str) -> pd.Series | None:
    """The first grid row, in cost order, where the flow is no longer flagged.

    ``grid`` needs a boolean column named ``flagged`` (such as ``alert``) for
    the original and allowed rows. Cost order is dilation first, then padding,
    as in the attack: slowing costs the attacker throughput, padding only bytes.
    Returns None if the original is not flagged or nothing evades.
    """
    scored = grid[grid["status"].isin([ORIGINAL, ALLOWED])]
    original = scored[scored["status"] == ORIGINAL]
    if original.empty or not bool(original[flagged].iloc[0]):
        return None
    evading = scored[~scored[flagged].astype(bool)]
    return None if evading.empty else evading.iloc[0]


def score_change(change: float) -> str | None:
    """A change in score as shown, or None if it rounds to zero at that precision."""
    shown = f"{change:+.3f}"
    return None if float(shown) == 0 else shown
