"""Labelled sample files of test flows, for trying the service and the dashboard.

A sample is drawn only from the test partition of the served model's split, so
the model never saw these flows in training, and is written under ``data/``,
which is not committed: the datasets' terms do not allow redistributing them.
Attack families are capped rather than sampled in proportion, so that every
family is represented; rates measured on a sample therefore describe the sample,
not the dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from robustnids.splits import TEST, LoadedSplit

# Needed besides the features: the perturbations read the protocol.
EXTRA_COLUMNS: tuple[str, ...] = ("protocol", "family", "is_attack")


def draw_sample(
    frame: pd.DataFrame,
    split: LoadedSplit,
    features: list[str],
    benign: int = 2_000,
    per_family: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Up to ``benign`` benign and ``per_family`` attack test flows per family.

    Rows keep their order in the dataset; ``flow_id`` is the row's position in
    the processed data, so a flow can be found again.
    """
    rng = np.random.default_rng(seed)
    test = np.flatnonzero(split.partition == TEST)
    families = frame["family"].astype(str).to_numpy()[test]
    chosen = []
    for family in sorted(set(families)):
        rows = test[families == family]
        cap = benign if family == "benign" else per_family
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        chosen.append(rows)
    rows = np.sort(np.concatenate(chosen))
    sample = frame.iloc[rows][[*features, *EXTRA_COLUMNS]].copy()
    sample["family"] = sample["family"].astype(str)
    sample.insert(0, "flow_id", rows)
    return sample.reset_index(drop=True)
