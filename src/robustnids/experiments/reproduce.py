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

Records written before a field was added to the pipeline (recall intervals and
the per-day breakdown in Milestone 5, ``calibration`` and ``defence`` in
Milestone 7) lack it. Such a field is accepted, and listed in the
report, only if its rerun value describes the same run: no defence, no added
training flows. Any other field missing from the committed record is a
difference. Records of Milestone 4 were stored directly under ``runs/``; a rerun
record under ``runs/<split>/`` is paired with one there if that is where the
committed record is.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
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


def _a_proportion(value: object) -> bool:
    """A number in [0, 1], allowing for rounding at either end."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and -THRESHOLD_TOLERANCE <= value <= 1 + THRESHOLD_TOLERANCE
    )


# Fields added to every record after some records were committed, and the rerun
# values that show the rerun is still the same run as the older record. "*"
# matches any one key (a split, threshold or family).
ADDED_LATER: dict[tuple[str, ...], Callable[[object], bool]] = {
    # Milestone 5: confidence intervals on each family's recall, and a per-day
    # breakdown of the test partition; both are extra measurements. A Wilson
    # bound at 0 or 1 can come out a rounding error beyond it (1.0000000000000002).
    ("test", "*", "operating_points", "*", "families", "*", "recall_low"): lambda v: (
        _a_proportion(v)
    ),
    ("test", "*", "operating_points", "*", "families", "*", "recall_high"): lambda v: (
        _a_proportion(v)
    ),
    ("test", "by_day"): lambda value: isinstance(value, dict),
    # Milestone 7: calibration is an extra measurement; a run without a defence
    # records no defence and no added training flows.
    ("calibration",): lambda value: isinstance(value, dict),
    ("defence",): lambda value: (
        isinstance(value, dict)
        and value.get("name") == "none"
        and set(value) == {"name"}
    ),
    ("partition_sizes", "extra_training"): lambda value: value == 0,
    # Decision 0012: earlier runs all treated Attempted flows as benign.
    ("attempted",): lambda value: value == "benign",
}


def added_later_pattern(field: tuple[str, ...]) -> tuple[str, ...] | None:
    """The ``ADDED_LATER`` pattern a field matches, if any."""
    for pattern in ADDED_LATER:
        if len(pattern) == len(field) and all(
            want in ("*", got) for want, got in zip(pattern, field, strict=True)
        ):
            return pattern
    return None


def tolerance(path: tuple[str, ...]) -> float:
    """How far a value at this path may differ: 0 means exactly equal."""
    if path[-1] == "threshold" or (path and path[0] == "thresholds"):
        return THRESHOLD_TOLERANCE
    if path[-1] in SCORE_KEYS:
        return SCORE_TOLERANCE
    return 0.0


def differences(
    reference: object,
    rerun: object,
    path: tuple[str, ...] = (),
    added: list[str] | None = None,
) -> list[str]:
    """Every place the rerun differs from the reference beyond its tolerance.

    Fields the reference predates (``ADDED_LATER``) that pass their check are
    appended to ``added`` instead of being reported as differences.
    """
    where = "/".join(path) or "record"
    if path and path[-1] in NOT_COMPARED:
        return []
    if isinstance(reference, dict) and isinstance(rerun, dict):
        found = []
        for key in sorted(reference.keys() | rerun.keys()):
            if key in NOT_COMPARED:
                continue
            field = (*path, key)
            if key not in rerun:
                found.append(f"{where}/{key}: missing from the rerun")
            elif key not in reference:
                pattern = added_later_pattern(field)
                if pattern is not None and ADDED_LATER[pattern](rerun[key]):
                    if added is not None:
                        added.append("/".join(field))
                else:
                    found.append(f"{where}/{key}: not in the committed record")
            else:
                found += differences(reference[key], rerun[key], field, added)
        return found
    if isinstance(reference, list) and isinstance(rerun, list):
        if len(reference) != len(rerun):
            return [f"{where}: {len(rerun)} items, committed {len(reference)}"]
        found = []
        for index, (left, right) in enumerate(zip(reference, rerun, strict=True)):
            found += differences(left, right, (*path, str(index)), added)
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
    added: tuple[str, ...] = ()  # fields the committed record predates

    @property
    def reproduced(self) -> bool:
        return not self.differences


def _records(directory: Path) -> Iterator[Path]:
    return iter(sorted(directory.glob("*/runs/**/*_seed*.json")))


def committed_path(reference_dir: Path, relative: Path) -> Path:
    """The committed record a rerun record should be compared with.

    The same path, or, for an experiment whose records were stored directly
    under ``runs/`` (Milestone 4), the record of that name there.
    """
    same = reference_dir / relative
    if same.is_file() or len(relative.parts) != 4:
        return same
    experiment, runs, _split, name = relative.parts
    return reference_dir / experiment / runs / name


def compare_dirs(reference_dir: Path, rerun_dir: Path) -> list[RunComparison]:
    """Compare every rerun record with its committed counterpart."""
    comparisons = []
    for path in _records(rerun_dir):
        relative = path.relative_to(rerun_dir)
        rerun = json.loads(path.read_text(encoding="utf-8"))
        committed = committed_path(reference_dir, relative)
        if not committed.is_file():
            comparisons.append(
                RunComparison(
                    relative.as_posix(),
                    ("no committed record at this path",),
                    None,
                    rerun,
                )
            )
            continue
        reference = json.loads(committed.read_text(encoding="utf-8"))
        if reference.get("split") != rerun.get("split"):
            comparisons.append(
                RunComparison(
                    relative.as_posix(),
                    (
                        f"split: rerun {rerun.get('split')!r}, committed "
                        f"{reference.get('split')!r}",
                    ),
                    reference,
                    rerun,
                )
            )
            continue
        added: list[str] = []
        found = differences(reference, rerun, added=added)
        comparisons.append(
            RunComparison(
                relative.as_posix(), tuple(found), reference, rerun, tuple(added)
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
    newer: dict[str, set[str]] = {}
    for comparison in comparisons:
        for field in comparison.added:
            parts = tuple(field.split("/"))
            pattern = added_later_pattern(parts) or parts
            newer.setdefault(comparison.rerun["experiment"], set()).add(
                "/".join(pattern)
            )
    if newer:
        lines += [
            "",
            "## Fields the committed records predate",
            "",
            "These committed records were written before the pipeline recorded "
            "these fields (`*` stands for any split, threshold or family). The rerun "
            "values were checked to describe the same run (no defence, no added "
            "training flows; recall intervals, the per-day breakdown and calibration "
            "are additional measurements) and are not otherwise compared.",
            "",
            "| Experiment | Fields |",
            "|---|---|",
            *(
                f"| {experiment} | {', '.join(f'`{f}`' for f in sorted(fields))} |"
                for experiment, fields in sorted(newer.items())
            ),
        ]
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
