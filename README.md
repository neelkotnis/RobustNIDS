# RobustNIDS

**Adversarially Robust and Generalisable Machine Learning for Network Intrusion Detection**

Machine-learning intrusion detectors often report near-perfect scores on benchmark
datasets. This project examines how much of that performance survives once evaluation
leakage is removed, when the detector meets later traffic or attack families it never
saw in training, and when an attacker makes constrained changes to flow statistics. It
then measures whether defensive techniques improve robustness, and what they cost in
false alarms and inference time.

> **Status:** early development; milestone progress is tracked in
> [docs/ROADMAP.md](docs/ROADMAP.md). No experimental results exist yet, and none are
> reported here until they are produced by the pipeline.

## Findings so far

- **Random splits overstate performance on CIC-IDS2017.** In a stratified random split
  of the corrected release, 44.6% of test attack flows have an exact copy in training;
  grouping identical flows removes this, but splitting by time alone still leaves
  37.6% ([split summary](reports/splits/cicids2017_improved/summary.md)).
- **Known attack families are easy.** On a leakage-aware time-block split, tree
  ensembles detect essentially every test attack at a 1% false-positive rate, which
  says little about unseen attacks ([results](docs/RESULTS.md)).
- Next: detection of attack families never seen in training, and of later traffic.

## Research questions

| ID | Question |
|----|----------|
| RQ1 | How well do different models detect attacks under leakage-controlled evaluation splits? |
| RQ2 | How much does performance degrade under temporal shift and unseen attack families? |
| RQ3 | Can constrained, physically interpretable changes to flow features cause malicious flows to evade detection? |
| RQ4 | Which defences improve robustness, and do they also help on unseen attack families? |
| RQ5 | What trade-offs exist between detection quality, false alarms, robustness and inference cost? |

The full research brief, including positioning against recent work, is in
[docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md). Planned milestones are in
[docs/ROADMAP.md](docs/ROADMAP.md).

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), Git and Python 3.11. uv can install
Python itself; on Windows machines where Application Control blocks uv-managed
interpreters, install Python 3.11 from python.org instead and set
`UV_PYTHON_PREFERENCE=only-system`. Commands are written as `python -m ...` because
some policies also block the launcher executables that uv generates.

```bash
git clone <repository-url>
cd RobustNIDS
uv sync
uv run python -m pytest
```

## Data pipeline

The primary dataset is the corrected CIC-IDS2017 release of Liu et al. (2022); see
[decision 0003](docs/decisions/0003-primary-dataset.md). Raw downloads are never
modified, and are not redistributed in this repository. See
[data/README.md](data/README.md) for download instructions.

1. **Record provenance** immediately after downloading. This hashes every raw file and
   writes a manifest that is committed to the repository:

   ```bash
   uv run python -m robustnids provenance record data/raw/cicids2017_improved --dataset cicids2017_improved --source-url <official-download-url>
   ```

2. **Ingest.** Verifies the raw files against the manifest, checks every daily file
   against the expected 91-column schema, and writes one typed Parquet file per capture
   day to `data/processed/cicids2017_improved/`:

   ```bash
   uv run python -m robustnids data ingest
   ```

3. **Audit.** Writes the data quality report (labels, missing and infinite values,
   duplicates, derived-feature identities, and overlap under a random split) to
   `reports/data_audit/cicids2017_improved/`:

   ```bash
   uv run python -m robustnids data audit
   ```

4. **Build evaluation splits.** Writes a manifest for each split regime (random,
   duplicate-grouped, time-block, day-forward and one leave-one-family-out split per
   evaluated attack family) to `data/splits/cicids2017_improved/`, and a summary with
   per-family counts and memorisation risk to `reports/splits/cicids2017_improved/`:

   ```bash
   uv run python -m robustnids splits make
   ```

5. **Run an experiment.** Each experiment is a TOML file in `configs/experiments/`.
   Running one trains every listed model on the split's training partition, fixes alert
   thresholds on validation benign traffic at 1% and 0.1% false-positive rates, and
   scores the test partition once. It writes a run record per model (configuration,
   git commit, data hash, timings and metrics) and a summary to
   `reports/experiments/<id>/`:

   ```bash
   uv run python -m robustnids experiment run configs/experiments/E01_time_block_baselines.toml
   ```

   Commit your changes before running, so each record points at the exact code that
   produced it.

Tests in `tests/test_real_data.py` re-check the real data and every split's guarantees
whenever the processed dataset is present, and are skipped elsewhere.

## Repository layout

```
src/robustnids/   Python package (pipeline code)
tests/            Automated tests, using small synthetic fixtures only
docs/             Research brief, roadmap, literature and decision records
data/             Local datasets (ignored by Git) and committed provenance manifests
reports/          Generated reports, such as the data quality audit
```

## How this project is built

The research direction, methodology decisions and reviews are mine. The code is written
with AI assistance (Anthropic's Claude) under my direction: each change is specified,
reviewed, tested and committed by me in small steps. Architectural decisions and their
reasoning are recorded in [docs/decisions/](docs/decisions/).

## Licence and citation

The code is released under the [MIT licence](LICENSE). To cite the software or its
evaluation splits, use the metadata in [CITATION.cff](CITATION.cff); GitHub shows it
under "Cite this repository".

## Datasets

- **CIC-IDS2017**: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating
  a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP, 2018.
- **Corrected CIC-IDS2017** (primary dataset): L. Liu, G. Engelen, T. Lynar, D. Essam and
  W. Joosen, "Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and
  CSE-CIC-IDS-2018," IEEE CNS, 2022.
- **UNSW-NB15**: N. Moustafa and J. Slay, "UNSW-NB15: A Comprehensive Data Set for Network
  Intrusion Detection Systems," MilCIS, 2015.
