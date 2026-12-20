"""Figures for the README and the report, drawn only from the committed run records.

``robustnids figures`` writes them to ``docs/images``. Like the summaries, they are
generated, never edited: every bar is a mean over the seeds recorded in
``reports/experiments``, read through :mod:`robustnids.serving.results`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from robustnids.adversarial import attack
from robustnids.serving import results

MODELS = ("logreg", "random_forest", "xgboost", "mlp")
# Categorical slots 1-4 of the reference palette, as on the dashboard, so each
# model keeps its colour everywhere.
COLOURS = {
    "logreg": "#257de0",
    "random_forest": "#f47230",
    "xgboost": "#00b894",
    "mlp": "#f2a600",
}
INK, MUTED, GRID = "#191919", "#5f5f5f", "#e6e6e6"

QUESTIONS = (
    ("benchmark", "Benchmark split\n(time-block)"),
    ("unseen", "Attack family never\nseen in training"),
    ("later", "Day-forward split\n(only unseen families)"),
    ("evasion", "Under evasion\n(10× slower, 1 KB padding)"),
)


def headline_data(reports_dir: Path, configs_dir: Path) -> pd.DataFrame:
    """Recall at 1% FPR on CIC-IDS2017, per model, for each of four questions.

    Means over seeds: E02's time-block and day-forward splits, the mean of
    E03's six held-out families, and E04's recall under the full attack budget.
    """
    runs = results.runs(reports_dir, configs_dir)
    protocols = results.by_split(runs, "E02").set_index(["split", "model"])
    unseen = results.by_held_out_family(runs, "E03").groupby("model")["recall"]
    rows = []
    for model in MODELS:
        grid = results.robust_recall(reports_dir, "E04", model)
        full = grid[
            (grid["dilation"] == max(attack.DILATIONS))
            & (grid["padding"] == max(attack.PADDINGS))
        ]
        values = {
            "benchmark": protocols.loc[("time_block", model), "recall"],
            "unseen": unseen.mean()[model],
            "later": protocols.loc[("day_forward", model), "recall"],
            "evasion": full["recall"].item(),
        }
        rows += [
            {"question": question, "model": model, "recall": float(value)}
            for question, value in values.items()
        ]
    return pd.DataFrame(rows)


def headline_figure(data: pd.DataFrame, path: Path) -> Path:
    """Grouped bars: the four questions, one bar per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(11, 5.6), dpi=200)
    figure.patch.set_facecolor("white")
    width = 0.19
    for index, model in enumerate(MODELS):
        values = [
            data.loc[
                (data["question"] == q) & (data["model"] == model), "recall"
            ].item()
            for q, _ in QUESTIONS
        ]
        positions = [
            group + (index - (len(MODELS) - 1) / 2) * width
            for group in range(len(QUESTIONS))
        ]
        axes.bar(
            positions,
            values,
            width=width,
            color=COLOURS[model],
            edgecolor="white",
            linewidth=1.5,
            label=results.MODEL_LABELS[model],
            zorder=3,
        )
        for position, value in zip(positions, values, strict=True):
            if value < 0.03:  # too short to see: say what it is
                axes.text(
                    position,
                    0.012,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=MUTED,
                    zorder=4,
                )
    for group, (question, _) in enumerate(QUESTIONS):
        chosen = data.loc[data["question"] == question, "recall"]
        span = f"{chosen.min():.2f}–{chosen.max():.2f}"
        axes.text(
            group,
            chosen.max() + 0.03,
            span,
            ha="center",
            va="bottom",
            fontsize=11,
            color=INK,
            fontweight="bold",
        )
    axes.set_xticks(range(len(QUESTIONS)), [label for _, label in QUESTIONS])
    axes.set_ylim(0, 1.12)
    axes.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes.set_ylabel("Share of attacks detected (recall)", color=MUTED, fontsize=10)
    axes.tick_params(colors=MUTED, labelsize=10, length=0)
    for label in axes.get_xticklabels():
        label.set_color(INK)
        label.set_fontsize(11)
    axes.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=len(MODELS),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    figure.suptitle(
        "Near-perfect on the benchmark split; not on attack families never seen",
        x=0.07,
        ha="left",
        fontsize=15,
        color=INK,
        fontweight="bold",
    )
    axes.set_title(
        "Corrected CIC-IDS2017, recall at a 1% false-positive rate, mean of three "
        "seeds (E02–E04). Range per group in bold.",
        loc="left",
        fontsize=10,
        color=MUTED,
        pad=14,
    )
    figure.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.22)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(figure)
    return path


def write_all(reports_dir: Path, configs_dir: Path, out_dir: Path) -> list[Path]:
    data = headline_data(reports_dir, configs_dir)
    return [headline_figure(data, out_dir / "headline.png")]
