"""Binary targets and attack families for the corrected CIC-IDS2017 release.

Implements decision 0004: Attempted flows are benign for the binary task, and
labels are grouped into attack families by behaviour, so that a held-out
family cannot be recognised from a near-identical sibling label.
"""

from __future__ import annotations

import pandas as pd

from robustnids.data.cicids2017 import ATTEMPTED_COLUMN, LABEL_COLUMN

BENIGN_FAMILY = "benign"
ATTEMPTED_SUFFIX = " - Attempted"

FAMILY_BY_LABEL: dict[str, str] = {
    "BENIGN": BENIGN_FAMILY,
    "FTP-Patator": "brute_force",
    "SSH-Patator": "brute_force",
    "DoS Hulk": "dos",
    "DoS GoldenEye": "dos",
    "DoS Slowloris": "dos",
    "DoS Slowhttptest": "dos",
    "DDoS": "ddos",
    # A port scan run from the compromised host; its flows are identical to
    # Friday's port scan (see docs/DATA_AUDIT_FINDINGS.md, section 3).
    "Portscan": "port_scan",
    "Infiltration - Portscan": "port_scan",
    "Botnet": "botnet",
    "Web Attack - Brute Force": "web_attack",
    "Web Attack - XSS": "web_attack",
    "Web Attack - SQL Injection": "web_attack",
    "Infiltration": "infiltration",
    "Heartbleed": "heartbleed",
}

# Families large enough to be held out and evaluated as unseen attacks.
EVALUATED_FAMILIES: tuple[str, ...] = (
    "brute_force",
    "dos",
    "ddos",
    "port_scan",
    "botnet",
    "web_attack",
)
# Too small to evaluate (36 and 11 flows); reported descriptively only.
DESCRIPTIVE_ONLY_FAMILIES: tuple[str, ...] = ("infiltration", "heartbleed")


class UnknownLabelError(ValueError):
    """Raised for a label outside the documented taxonomy."""


def base_label(label: str) -> str:
    """Strip the Attempted suffix: ``DoS Hulk - Attempted`` -> ``DoS Hulk``."""
    return label.removesuffix(ATTEMPTED_SUFFIX)


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with target columns added.

    - ``attempted``: the attack tool connected but delivered no effective payload.
    - ``source_family``: family of the label without its Attempted suffix, so
      Attempted flows can still be traced to the attack that produced them.
    - ``family``: the training target family; ``benign`` for Attempted flows.
    - ``is_attack``: the binary target.
    """
    labels = frame[LABEL_COLUMN].astype("string")
    unique = pd.Series(labels.unique()).dropna()
    unknown = sorted(
        label for label in unique if base_label(label) not in FAMILY_BY_LABEL
    )
    if unknown:
        raise UnknownLabelError(f"Labels outside the taxonomy: {unknown}")

    attempted_by_label = {label: label.endswith(ATTEMPTED_SUFFIX) for label in unique}
    source_by_label = {label: FAMILY_BY_LABEL[base_label(label)] for label in unique}

    result = frame.copy()
    result["attempted"] = labels.map(attempted_by_label).astype(bool)
    result["source_family"] = labels.map(source_by_label).astype("category")
    family = (
        result["source_family"]
        .astype("string")
        .where(~result["attempted"], BENIGN_FAMILY)
    )
    result["family"] = family.astype("category")
    result["is_attack"] = (family != BENIGN_FAMILY).astype(bool)

    flagged = (result[ATTEMPTED_COLUMN] != -1).to_numpy()
    if (flagged != result["attempted"].to_numpy()).any():
        raise UnknownLabelError(
            "Attempted labels and the Attempted Category column disagree"
        )
    return result
