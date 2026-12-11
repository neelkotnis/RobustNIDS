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

ORIGINAL, ALLOWED, NOT_ALLOWED, INVALID = (
    "original",
    "allowed",
    "not allowed",
    "failed the validator",
)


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
