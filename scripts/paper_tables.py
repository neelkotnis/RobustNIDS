"""Write the tables the paper reports beyond the per-experiment summaries.

Every value is read from committed run records under reports/experiments and from
the CIC-IDS2017 audit tables under reports/data_audit; nothing is recomputed from
models or data. Run from the repository root:

    uv run python scripts/paper_tables.py

The output is reports/paper/tables.md.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from robustnids.data.labels import ATTEMPTED_SUFFIX, FAMILY_BY_LABEL, base_label

EXPERIMENTS = Path("reports/experiments")
AUDIT = Path("reports/data_audit/cicids2017_improved/tables")
OUTPUT = Path("reports/paper/tables.md")

SEEDS = (42, 43, 44)
FAMILIES = ("brute_force", "dos", "ddos", "port_scan", "botnet", "web_attack")
FAMILY_NAMES = {
    "brute_force": "Brute force",
    "dos": "DoS",
    "ddos": "DDoS",
    "port_scan": "Port scan",
    "botnet": "Botnet",
    "web_attack": "Web attack",
}
MODELS = {
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
}
FOREST = "random_forest"
FPRS = {"fpr_0.01": "1%", "fpr_0.001": "0.1%", "fpr_0.0001": "0.01%"}
# The four training configurations compared on unseen families. E11 reruns E03
# and E02's day-forward runs with identical confusion counts at 1% and 0.1%.
CONFIGURATIONS = {
    "None (E11)": "E11",
    "Duplicates (E10a)": "E10a",
    "Jitter (E10b)": "E10b",
    "Augmentation (E06c)": "E06c",
}


def record(experiment: str, split: str, model: str, seed: int) -> dict:
    path = EXPERIMENTS / experiment / "runs" / split / f"{model}_seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def point(experiment: str, split: str, model: str, seed: int, fpr: str) -> dict:
    return record(experiment, split, model, seed)["test"]["all"]["operating_points"][
        fpr
    ]


def recall(experiment: str, split: str, model: str, seed: int, fpr="fpr_0.01"):
    return point(experiment, split, model, seed, fpr)["recall"]


def held_out(experiment: str, model: str, families=FAMILIES, fpr="fpr_0.01"):
    """Recall of every held-out family run: six families times three seeds."""
    return [
        recall(experiment, f"loo_{family}", model, seed, fpr)
        for family in families
        for seed in SEEDS
    ]


def attempted_counts() -> dict[str, tuple[int, int]]:
    """Attempted and effective flows per family, from the audit's label counts."""
    with (AUDIT / "label_counts.csv").open(encoding="utf-8") as handle:
        totals = {row["label"]: int(row["total"]) for row in csv.DictReader(handle)}
    counts = {family: [0, 0] for family in FAMILIES}
    for label, total in totals.items():
        family = FAMILY_BY_LABEL.get(base_label(label))
        if family in counts:
            counts[family][0 if label.endswith(ATTEMPTED_SUFFIX) else 1] += total
    return {
        family: (attempted, effective)
        for family, (attempted, effective) in counts.items()
    }


def mean(values) -> float:
    return statistics.fmean(values)


def median(values) -> float:
    return statistics.median(values)


def seeds(values) -> str:
    return " / ".join(f"{value:.2f}" for value in values)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines + [""]


def attempted_section() -> list[str]:
    counts = attempted_counts()
    rows = [
        [
            FAMILY_NAMES[family],
            f"{counts[family][0]:,}",
            f"{counts[family][1]:,}",
            f"{counts[family][0] / counts[family][1]:.2f}",
        ]
        for family in FAMILIES
    ]
    return [
        "## Attempted flows per held-out family",
        "",
        "Attempted flows are counted as benign (decision 0004), so in E03 a held-out "
        "family's own Attempted flows stay in training as benign traffic.",
        "",
        *table(["Family", "Attempted (benign)", "Effective (attack)", "Ratio"], rows),
    ]


def labelling_section() -> list[str]:
    rows = []
    for model, name in MODELS.items():
        benign, excluded = held_out("E11", model), held_out("E12", model)
        rows.append(
            [
                name,
                f"{mean(benign):.3f}",
                f"{median(benign):.3f}",
                f"{mean(excluded):.3f}",
                f"{median(excluded):.3f}",
            ]
        )
    return [
        "## Held-out families under both labellings (1% false-positive rate)",
        "",
        "Over 18 runs per model. *Benign*: Attempted flows counted as benign (E11, "
        "identical to E03). *Excluded*: removed from every partition (E12).",
        "",
        *table(
            [
                "Model",
                "Benign: mean",
                "Benign: median",
                "Excluded: mean",
                "Excluded: median",
            ],
            rows,
        ),
    ]


def controls_section() -> list[str]:
    header = ["Model", *CONFIGURATIONS]
    means, medians, no_scan, day_forward = [], [], [], []
    others = tuple(family for family in FAMILIES if family != "port_scan")
    for model, name in MODELS.items():
        runs = {label: held_out(e, model) for label, e in CONFIGURATIONS.items()}
        means.append([name, *(f"{mean(v):.3f}" for v in runs.values())])
        medians.append([name, *(f"{median(v):.3f}" for v in runs.values())])
        no_scan.append(
            [
                name,
                *(
                    f"{mean(held_out(e, model, others)):.3f}"
                    for e in CONFIGURATIONS.values()
                ),
            ]
        )
        day_forward.append(
            [
                name,
                *(
                    seeds(recall(e, "day_forward", model, seed) for seed in SEEDS)
                    for e in CONFIGURATIONS.values()
                ),
            ]
        )
    per_family = [
        [
            FAMILY_NAMES[family],
            *(
                seeds(
                    recall(e, f"loo_{family}", "random_forest", seed) for seed in SEEDS
                )
                for e in CONFIGURATIONS.values()
            ),
        ]
        for family in FAMILIES
    ]
    return [
        "## Augmentation and its controls on unseen families (1% false-positive rate)",
        "",
        "Mean over the six held-out families and three seeds (18 runs):",
        "",
        *table(header, means),
        "Median over the same 18 runs:",
        "",
        *table(header, medians),
        "Mean over the five families other than port scan (15 runs; post hoc):",
        "",
        *table(header, no_scan),
        "Random forest, recall of each held-out family, seeds 42 / 43 / 44:",
        "",
        *table(["Held-out family", *CONFIGURATIONS], per_family),
        "Day-forward split, recall for seeds 42 / 43 / 44:",
        "",
        *table(header, day_forward),
    ]


def strict_section() -> list[str]:
    header = ["Model", "Time-block", "Held-out families", "Day-forward"]
    rows = []
    for model, name in MODELS.items():
        cells = []
        for split in ("time_block", None, "day_forward"):
            values = []
            for fpr in FPRS:
                if split is None:
                    values.append(mean(held_out("E11", model, fpr=fpr)))
                else:
                    values.append(
                        mean(recall("E11", split, model, seed, fpr) for seed in SEEDS)
                    )
            cells.append(" / ".join(f"{value:.2f}" for value in values))
        rows.append([name, *cells])
    dos = [
        [
            name,
            *(
                f"{mean(recall('E11', 'loo_dos', model, s, fpr) for s in SEEDS):.2f}"
                for fpr in FPRS
            ),
        ]
        for model, name in MODELS.items()
    ]
    realised = sorted(
        json.loads(path.read_text(encoding="utf-8"))["test"]["all"]["operating_points"][
            "fpr_0.0001"
        ]["false_positives_per_10k_benign"]
        * 100
        for path in (EXPERIMENTS / "E11" / "runs").glob("*/*.json")
    )
    return [
        "## Three false-positive rates (E11)",
        "",
        "Recall at 1% / 0.1% / 0.01%, mean over seeds (held-out: also over the six "
        "families). The 0.01% thresholds rest on a few dozen benign validation flows "
        "or fewer, so that column is coarse.",
        "",
        *table(header, rows),
        "Held-out DoS at 1% / 0.1% / 0.01%:",
        "",
        *table(["Model", *FPRS.values()], dos),
        "Realised false positives per million benign test flows at the 0.01% "
        f"threshold, over {len(realised)} runs: median {median(realised):.0f}, "
        f"lowest {realised[0]:.0f}, second highest {realised[-2]:.0f}, highest "
        f"{realised[-1]:.0f} (target 100).",
        "",
    ]


def main() -> None:
    lines = [
        "# Tables for the paper",
        "",
        "Generated by `scripts/paper_tables.py` from the committed run records and "
        "audit tables. Do not edit by hand.",
        "",
        *attempted_section(),
        *labelling_section(),
        *controls_section(),
        *strict_section(),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
