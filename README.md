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

## Recording dataset provenance

Raw datasets are never modified. Immediately after downloading a dataset into
`data/raw/<dataset>/`, record the size and SHA-256 hash of every file:

```bash
uv run python -m robustnids provenance record data/raw/cicids2017 --dataset cicids2017 --source-url <official-download-url>
```

This writes `data/manifests/cicids2017.json`, which is committed to the repository.
Later pipeline stages check the raw files against it:

```bash
uv run python -m robustnids provenance verify data/raw/cicids2017 --manifest data/manifests/cicids2017.json
```

Datasets are not redistributed in this repository. See [data/README.md](data/README.md).

## Repository layout

```
src/robustnids/   Python package (pipeline code)
tests/            Automated tests, using small synthetic fixtures only
docs/             Research brief, roadmap, literature and decision records
data/             Local datasets (ignored by Git) and committed provenance manifests
```

## How this project is built

The research direction, methodology decisions and reviews are mine. The code is written
with AI assistance (Anthropic's Claude) under my direction: each change is specified,
reviewed, tested and committed by me in small steps. Architectural decisions and their
reasoning are recorded in [docs/decisions/](docs/decisions/).

## Datasets and citation

- **CIC-IDS2017**: I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating
  a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP, 2018.
- **UNSW-NB15**: N. Moustafa and J. Slay, "UNSW-NB15: A Comprehensive Data Set for Network
  Intrusion Detection Systems," MilCIS, 2015.

The version of CIC-IDS2017 used as the primary dataset is still to be confirmed; see
[docs/decisions/0003-primary-dataset.md](docs/decisions/0003-primary-dataset.md).
