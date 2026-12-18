"""Compare rerun records with the committed ones (docs/REPRODUCIBILITY.md, section 3).

Every rerun record is paired with the committed record at the same path under
its experiment (``<id>/runs/<split>/<model>_seed<n>.json``, or ``<id>/runs/...``
for experiments with one split), and every value in it is compared:

- timings and the environment are not compared: they are expected to differ;
- thresholds may differ by rounding (relative and absolute 1e-12), because the
  random forest adds its trees' votes in no fixed order;
- ranking metrics, Brier scores and training losses may differ by at most 1e-6,
  for the same reason;
- everything else must be exactly equal: partition sizes, defence counts,
  confusion counts, per-family counts, attack grids, and every rate computed
  from them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

NOT_COMPARED = frozenset(
    {"timing", "environment", "attack_seconds", "preparation_seconds"}
)
THRESHOLD_TOLERANCE = 1e-12
SCORE_TOLERANCE = 1e-6
SCORE_KEYS = frozenset(
    {
        "roc_auc",
        "pr_auc",
        "brier",
        "test_brier_raw",
        "test_brier_calibrated",
        "best_holdout_loss",
        "final_holdout_loss",
        "final_loss",
        "gradient_norm",
    }
)
MAX_LISTED = 20  # differences listed per run; the rest are counted


def tolerance(path: tuple[str, ...]) -> float:
    """How far a value at this path may differ: 0 means exactly equal."""
    if path[-1] == "threshold" or (path and path[0] == "thresholds"):
        return THRESHOLD_TOLERANCE
    if path[-1] in SCORE_KEYS:
        return SCORE_TOLERANCE
    return 0.0


def differences(
    reference: object, rerun: object, path: tuple[str, ...] = ()
) -> list[str]:
    """Every place the rerun differs from the reference beyond its tolerance."""
    where = "/".join(path) or "record"
    if path and path[-1] in NOT_COMPARED:
        return []
    if isinstance(reference, dict) and isinstance(rerun, dict):
        found = []
        for key in sorted(reference.keys() | rerun.keys()):
            if key in NOT_COMPARED:
                continue
            if key not in rerun:
                found.append(f"{where}/{key}: missing from the rerun")
            elif key not in reference:
                found.append(f"{where}/{key}: not in the committed record")
            else:
                found += differences(reference[key], rerun[key], (*path, key))
        return found
    if isinstance(reference, list) and isinstance(rerun, list):
        if len(reference) != len(rerun):
            return [f"{where}: {len(rerun)} items, committed {len(reference)}"]
        found = []
        for index, (left, right) in enumerate(zip(reference, rerun, strict=True)):
            found += differences(left, right, (*path, str(index)))
        return found
    numbers = (int, float)
    if (
        isinstance(reference, numbers)
        and isinstance(rerun, numbers)
        and not isinstance(reference, bool)
        and not isinstance(rerun, bool)
    ):
        allowed = tolerance(path)
        same = (
            reference == rerun
            if allowed == 0
            else math.isclose(reference, rerun, rel_tol=allowed, abs_tol=allowed)
        )
        return [] if same else [f"{where}: rerun {rerun!r}, committed {reference!r}"]
    if reference != rerun:
        return [f"{where}: rerun {rerun!r}, committed {reference!r}"]
    return []


@dataclass(frozen=True)
class RunComparison:
    record: str  # path under the experiments folder, with forward slashes
    differences: tuple[str, ...]
    reference: dict | None
    rerun: dict

    @property
    def reproduced(self) -> bool:
        return not self.differences


def _records(directory: Path) -> Iterator[Path]:
    return iter(sorted(directory.glob("*/runs/**/*_seed*.json")))


def compare_dirs(reference_dir: Path, rerun_dir: Path) -> list[RunComparison]:
    """Compare every rerun record with its committed counterpart."""
    comparisons = []
    for path in _records(rerun_dir):
        relative = path.relative_to(rerun_dir).as_posix()
        rerun = json.loads(path.read_text(encoding="utf-8"))
        committed = reference_dir / relative
        if not committed.is_file():
            comparisons.append(
                RunComparison(
                    relative, ("no committed record at this path",), None, rerun
                )
            )
            continue
        reference = json.loads(committed.read_text(encoding="utf-8"))
        comparisons.append(
            RunComparison(
                relative, tuple(differences(reference, rerun)), reference, rerun
            )
        )
    if not comparisons:
        raise FileNotFoundError(f"No rerun records under {rerun_dir}")
    return comparisons


def _environment_line(label: str, records: list[dict]) -> list[str]:
    commits = sorted({r["environment"]["git"]["commit"][:7] for r in records})
    dirty = any(r["environment"]["git"]["dirty"] is not False for r in records)
    platforms = sorted({r["environment"]["platform"] for r in records})
    pythons = sorted({r["environment"]["python"] for r in records})
    libraries: dict[str, set[str]] = {}
    for record in records:
        for name, version in record["environment"]["libraries"].items():
            libraries.setdefault(name, set()).add(version)
    return [
        f"- **{label}:** commit {', '.join(commits)}"
        + (" (some with uncommitted changes)" if dirty else " (clean)")
        + f"; Python {', '.join(pythons)} on {', '.join(platforms)}; "
        + ", ".join(
            f"{name} {'/'.join(sorted(versions))}"
            for name, versions in sorted(libraries.items())
        )
    ]


def render_report(comparisons: list[RunComparison]) -> str:
    """The reproduction report: environments, a summary, and every difference."""
    reruns = [c.rerun for c in comparisons]
    references = [c.reference for c in comparisons if c.reference is not None]
    reproduced = sum(c.reproduced for c in comparisons)
    lines = [
        "# Reproduction from a clean clone",
        "",
        "Generated by `robustnids experiment compare`; criteria in "
        "[docs/REPRODUCIBILITY.md](../../docs/REPRODUCIBILITY.md), section 3: "
        "counts, grids and the rates computed from them must be equal, thresholds "
        f"within {THRESHOLD_TOLERANCE:g} and ranking metrics and losses within "
        f"{SCORE_TOLERANCE:g}; timings and environments are not compared.",
        "",
        f"**{reproduced} of {len(comparisons)} rerun records reproduce the committed "
        "ones.**",
        "",
        *_environment_line("Rerun", reruns),
        *(_environment_line("Committed", references) if references else []),
        "- **Data:** "
        + ", ".join(sorted({r["source_sha256"][:12] for r in reruns}))
        + " (SHA-256 of the processed data, first 12 characters)",
        "",
        "| Experiment | Records | Reproduced | Seeds |",
        "|---|---:|---:|---|",
    ]
    by_experiment: dict[str, list[RunComparison]] = {}
    for comparison in comparisons:
        by_experiment.setdefault(comparison.rerun["experiment"], []).append(comparison)
    for experiment, group in sorted(by_experiment.items()):
        seeds = sorted({c.rerun["seed"] for c in group})
        lines.append(
            f"| {experiment} | {len(group)} | {sum(c.reproduced for c in group)} | "
            f"{', '.join(map(str, seeds))} |"
        )
    failed = [c for c in comparisons if not c.reproduced]
    lines += ["", "## Differences", ""]
    if not failed:
        lines.append("None.")
    for comparison in failed:
        lines += ["", f"### `{comparison.record}`", ""]
        shown = comparison.differences[:MAX_LISTED]
        lines += [f"- `{difference}`" for difference in shown]
        hidden = len(comparison.differences) - len(shown)
        if hidden:
            lines.append(f"- and {hidden} more")
    return "\n".join(lines) + "\n"
