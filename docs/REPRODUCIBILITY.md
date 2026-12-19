# Reproduction from a clean clone, and the first release (Milestone 10)

**Status:** Accepted (19 December 2026); see
[decision 0011](decisions/0011-reproduction-criteria-and-release.md).

Every reported number already carries its commit, data hash and configuration, and
several experiments were checked against earlier ones (E05a against E04, E06a against
E03, the served model against E05c). Milestone 10 closes the loop: a fresh clone, with
nothing but the raw downloads and the committed code, must rebuild the data and
reproduce a cross-section of the results, and the outcome is committed as a report.
It then publishes version 1.0.0 with the served model attached.

The write-up (research report, presentation, demonstration video) is planned
separately, because its format and audience are the maintainer's decision.

## 1. What is rerun

The 16 experiments took about 31 hours of training and attack time on the
development laptop, too long to repeat as a check. Seed 42 of eight experiments covers
every research question and both datasets in about 3.7 hours of training (129 runs),
about 6 hours with data preparation:

| Experiment | Question | Runs | Training and attack (h) |
|---|---|---|---|
| E01 baselines | RQ1 | 5 | 0.15 |
| E02 evaluation protocols | RQ1 | 16 | 0.45 |
| E03 unseen families | RQ2 | 24 | 0.74 |
| E04 constrained evasion | RQ3 | 4 | 0.16 |
| E05c augmentation, attacked | RQ4, RQ5 | 4 | 0.17 |
| E06c augmentation, unseen families and later days | RQ4, RQ5 | 28 | 0.88 |
| E07a UNSW-NB15 protocols | RQ1 | 12 | 0.32 |
| E08a UNSW-NB15 unseen families, later run | RQ2 | 36 | 0.82 |

The other experiments, and seeds 43 and 44, use the same code paths with other
settings, so this subset shows whether the pipeline as a whole reproduces from the
released code, not that every number would; the report will say so.

## 2. Procedure

On the same laptop, into a new folder, from `main` once the comparison code is merged:

1. `git clone`, then `uv sync --locked`.
2. Copy the raw downloads into `data/raw/`; `provenance verify` both datasets against
   the committed manifests.
3. `data ingest` and `data audit` for both datasets. The audit reports must be
   byte-identical to the committed ones.
4. `splits make --seeds 42` for both datasets. The split summaries must be
   byte-identical too: after steps 3 and 4, `git status` must show no changes.
5. Rerun the subset into `data/reproduction/experiments/` (not committed), seed 42
   only, with `--resume` so that interruptions cost nothing.
6. `experiment compare` (section 3) writes `reports/reproduction/report.md`, which is
   committed.
7. `model build`, which already must reproduce E05c, and the full test suite with the
   real-data tests.

On Windows PowerShell, from the folder that holds the working clone:

```powershell
git clone https://github.com/neelkotnis/RobustNIDS.git RobustNIDS-rerun
cd RobustNIDS-rerun
uv sync --locked
New-Item -ItemType Directory -Force data\raw | Out-Null
Copy-Item -Recurse ..\RobustNIDS\data\raw\cicids2017_improved data\raw\
Copy-Item -Recurse ..\RobustNIDS\data\raw\unsw_nb15 data\raw\
uv run python -m robustnids provenance verify data/raw/cicids2017_improved --manifest data/manifests/cicids2017_improved.json
uv run python -m robustnids provenance verify data/raw/unsw_nb15 --manifest data/manifests/unsw_nb15.json
uv run python -m robustnids data ingest
uv run python -m robustnids data ingest --dataset unsw_nb15
uv run python -m robustnids data audit
uv run python -m robustnids data audit --dataset unsw_nb15
uv run python -m robustnids splits make --seeds 42
uv run python -m robustnids splits make --dataset unsw_nb15 --seeds 42
git status --short   # must print nothing

$out = "data/reproduction/experiments"
foreach ($e in "E01_time_block_baselines", "E02_split_sensitivity", "E03_unseen_families",
               "E06c_perturbation_augmentation", "E07a_unsw_protocols", "E08a_unsw_unseen") {
    uv run python -m robustnids experiment run "configs/experiments/$e.toml" --seeds 42 --out-dir $out --resume
}
foreach ($e in "E04_constrained_evasion", "E05c_perturbation_augmentation") {
    uv run python -m robustnids adversarial attack "configs/experiments/$e.toml" --seeds 42 --out-dir $out --resume
}
uv run python -m robustnids experiment compare $out
```

If the laptop stops overnight, run the two loops again: `--resume` keeps every finished
run. The report is then copied into the working clone and committed there, with the
release preparation.

## 3. What counts as reproduced

A rerun record is compared with the committed record of the same experiment, split,
model and seed:

- **Exactly equal:** partition sizes, defence counts, every test confusion count at
  every threshold, per-family counts, and every cell of the attack grids. These decide
  every recall, false-positive rate and robust-recall figure in the results.
- **Equal within rounding:** thresholds (relative difference at most 1e-12) and
  ranking metrics such as ROC-AUC and PR-AUC (at most 1e-6). The random forest adds its
  trees' votes in parallel in no fixed order, which has already been measured to move
  these in late digits (RESULTS.md, reproducibility note).
- **Not compared:** timings, the commit and the environment, which are expected to
  differ.
- **Fields an older record predates:** records committed before Milestone 5 have no
  confidence intervals on per-family recall and no per-day breakdown, and records
  committed before Milestone 7 have no `calibration` or `defence` field and no
  `extra_training` partition size. The first comparison counted these as differences
  although no shared value differed; they are now accepted only if the rerun's values
  show the same run (no defence, no added training flows; intervals within 0 and 1;
  the intervals, the per-day breakdown and calibration are extra measurements), and
  the report lists them. Milestone 4 stored E01's records directly under `runs/`, and
  the comparison pairs them there.

The roadmap's original criterion was "within confidence intervals"; the results so far
show exact reproduction is achievable, so this plan holds the rerun to it. Any
difference is reported run by run, with its size, rather than summarised away.

## 4. Code

- `--seeds` on `experiment run` and `adversarial attack`: run only some of a
  configuration's seeds, so the subset needs no copies of the configurations.
- `robustnids experiment compare REFERENCE_DIR RERUN_DIR`: applies section 3 to every
  rerun record and writes the report: one line per run (reproduced, or each difference),
  and the commits, library versions and data hashes of both sides.
- Tests on synthetic records: identical records pass; a changed confusion count, grid
  cell or threshold beyond tolerance fails and is named; a missing record is reported.

## 5. The release

- Version 1.0.0 in `pyproject.toml` and `CITATION.cff` (with the release date), and a
  changelog entry summarising the study.
- After the milestone's pull request is merged, the model is rebuilt from the merge
  commit so its card names the released commit, and the maintainer creates the
  `v1.0.0` release on GitHub with three files attached: `model.joblib`,
  `model_card.json` and `SHA256SUMS.txt`.
- The README explains how to download the model and check it with `model check`
  before serving it, so the dashboard and service work without rebuilding.
- `docs/LITERATURE.md`: every source the write-up cites has its bibliographic details
  checked against the publisher's or archive's page, and its status reflects what was
  actually done.

## 6. Limits stated in the report

- One machine and operating system: reproduction on other hardware or Linux is not
  shown, although CI runs the test suite on both.
- One seed of eight experiments, as in section 1.
- The same raw downloads, verified by hash; the datasets' own hosting may change.

## 7. Decisions

Accepted at review on 19 December 2026 and recorded in
[decision 0011](decisions/0011-reproduction-criteria-and-release.md):

1. Rerun seed 42 of the eight experiments in section 1.
2. Hold the rerun to exact confusion counts and grids, with the stated tolerances for
   thresholds and ranking metrics (section 3).
3. Add `--seeds` and `experiment compare` (section 4).
4. Release 1.0.0 with the model as a release asset (section 5).
