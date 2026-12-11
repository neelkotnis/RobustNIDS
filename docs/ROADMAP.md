# Roadmap

A milestone is complete only after its acceptance criteria are verified and reviewed,
not when code merely exists.

| Milestone | Status |
|-----------|--------|
| M1 Project foundation | Complete |
| M2 Data acquisition and quality audit | Complete (explain-back pending) |
| M3 Preprocessing, feature sets and splits | Complete (explain-back pending) |
| M4 Baseline models | Complete (explain-back pending) |
| M5 Evaluation-protocol experiments (RQ1, RQ2) | Complete (explain-back pending) |
| M6 Adversarial robustness (RQ3) | Complete (explain-back pending) |
| M7 Defences (RQ4, RQ5) | Complete (explain-back pending) |
| M8 UNSW-NB15 replication | Complete (explain-back pending) |
| M9 Inference API and dashboard | Not started |
| M10 Reproducibility and write-up | Not started |

## M1 Project foundation

- [x] A fresh clone installs with `uv sync` and passes `uv run pytest`.
- [x] `ruff check` and `ruff format --check` pass; CI runs both on every push.
- [x] Dataset provenance can be recorded and verified from the command line.
- [x] Project brief, roadmap, literature list and decision records are committed.
- [x] No placeholder modules or unused dependencies.

## M2 Data acquisition and quality audit

- [x] Raw files are downloaded from the official source and their provenance is recorded.
- [x] One command converts raw CSVs into validated Parquet files.
- [x] A generated report covers labels per day, missing and infinite values, exact
  duplicates, duplicates with conflicting labels, connection and time overlap under
  random splitting, and empirical checks of derived-feature identities.
- [x] Row counts reconcile from raw to processed data.
- [x] The findings are summarised in `docs/DATA_AUDIT_FINDINGS.md`.
- [x] The proposed Milestone 3 decisions are approved (decision 0004).
- [ ] Explain-back review of the audit findings (held with the M3 review).

## M3 Preprocessing, feature sets and splits

- [x] Binary targets and attack families follow decision 0004.
- [x] Regression tests pin the real data's row, label and family counts, and pass on
  the real dataset.
- [x] Five split generators (random diagnostic, duplicate-grouped, time-block,
  day-forward, leave-one-family-out) write saved split manifests.
- [x] Tests prove that groups never cross split boundaries, on synthetic and real data.
- [x] Class counts are reported for every split, and each split documents what leakage
  it prevents and what remains.
- [x] Preprocessing is fit on training data only, with a test proving it.
- [x] The time-block size is chosen from partition composition before any model is
  trained (decision 0005).
- [ ] Explain-back review of M2 and M3.

## M4 Baseline models

- [x] Logistic regression (NumPy and scikit-learn), random forest, XGBoost and a
  PyTorch MLP behind one pipeline interface (decision 0006).
- [x] The NumPy logistic regression passes gradient and Hessian checks and reaches
  scikit-learn's optimum, including on an ill-conditioned problem (decision 0007).
- [x] Thresholds are selected on validation benign flows and frozen before testing,
  with a test proving test data cannot change them.
- [x] Every run writes a record with its commit, data hash, settings, timings and
  metrics.
- [x] E01 (all models on the time-block split) runs from one command on the real
  dataset, and its results are reviewed (`docs/RESULTS.md`).

## M5 Evaluation-protocol experiments

- [x] Experiment design recorded in decision 0008: three seeds selecting both split and
  model, one fixed configuration per model, Wilson intervals for small families, and
  per-day benign drift.
- [x] Splits regenerated for seeds 42, 43 and 44, with their summaries committed.
- [x] E02 (split sensitivity) and E03 (unseen attack families) run on the real dataset,
  every record from one clean commit.
- [x] Seed 42 reproduces the E01 time-block results exactly.
- [x] Results reviewed and interpreted in `docs/RESULTS.md`.
- [ ] Explain-back review of the E02 and E03 findings.

## M6 Adversarial robustness

- [x] `docs/THREAT_MODEL.md` is reviewed before any attack code is written.
- [x] The threat model's assumptions about the flow exporter (A1–A13) are checked on
  the real data, and the threat model is revised where they fail.
- [x] Every adversarial sample passes the constraint validator, checked by
  property-based tests.
- [x] Robustness is reported against perturbation budget, per model and per attack
  family (E04).
- [ ] Explain-back review of the threat model and the E04 findings.

## M7 Defences

- [x] `docs/DEFENCES.md` is reviewed before any defence code is written.
- [x] Adversarial training, perturbation augmentation, calibration with abstention, and
  feature hardening are implemented and tested.
- [x] Every defence is evaluated with an adaptive re-attack (E05) and on unseen attack
  families and the day-forward split (E06).
- [x] One combined table reports clean, adversarial, unseen-family and temporal results
  with training and inference costs.
- [ ] Explain-back review of the defences and the E05 and E06 findings.

## M8 UNSW-NB15 replication

- [x] `docs/UNSW_NB15.md` is reviewed before any code is written.
- [x] The full CSV files are downloaded, recorded in a manifest, ingested and audited.
- [x] Label handling, family sizes, feature sets and the feasibility of the evasion
  attack are decided in a decision record.
- [x] E07 (evaluation protocols) and E08 (unseen families, period-forward) are run;
  E09 (evasion) if the feature identities hold. They do not, so E09 is not run
  (decision 0009).
- [x] The results are compared with CIC-IDS2017 in `docs/RESULTS.md`.
- [ ] Explain-back review of the UNSW-NB15 audit, decision 0009 and the E07 and E08
  findings.

## M9 Inference API and dashboard

- FastAPI service with schema validation, benign/malicious/review-required decisions,
  model versioning and SQLite prediction logging.
- Streamlit dashboard that shows only pipeline-generated results.

## M10 Reproducibility and write-up

- A clean-clone rerun reproduces key metrics within their confidence intervals.
- README, research report, presentation and demonstration video are complete.
