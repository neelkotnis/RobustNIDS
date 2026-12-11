# Data directory

Datasets are not committed to Git: they are large and come with their own terms of use.
Download them only from the official sources.

```
data/
├── raw/<dataset>/        Original downloads, never modified (ignored by Git)
├── manifests/<dataset>.json
│                         SHA-256 provenance manifests (committed)
└── processed/<dataset>/  Pipeline outputs (ignored by Git)
```

## Corrected CIC-IDS2017 (primary dataset)

Download `CICIDS2017_improved.zip` from the CNS2022 dataset page of Liu et al.
(<https://intrusion-detection.distrinet-research.be/CNS2022/>) into
`data/raw/cicids2017_improved/`. Do not extract it; ingestion reads the CSVs directly
from the archive.

```bash
uv run python -m robustnids provenance verify data/raw/cicids2017_improved --manifest data/manifests/cicids2017_improved.json
```

If verification reports modified, missing or unexpected files, stop and re-download
rather than continuing with altered data. Ingestion runs the same check and refuses to
proceed on a mismatch.

## UNSW-NB15 (Milestone 8)

From the official project page (<https://research.unsw.edu.au/projects/unsw-nb15-dataset>),
follow the download link to the dataset's SharePoint folder and, from its CSV files,
download these into `data/raw/unsw_nb15/`, unchanged and with nothing else beside them:

- `UNSW-NB15_1.csv`, `UNSW-NB15_2.csv`, `UNSW-NB15_3.csv`, `UNSW-NB15_4.csv`
- `NUSW-NB15_features.csv` (spelled `NUSW` in the official folder)
- `UNSW-NB15_LIST_EVENTS.csv`
- `NUSW-NB15_GT.csv`, the ground truth
- `The UNSW-NB15 description.pdf`

The dataset may be used free of charge for academic research; commercial use needs
the authors' agreement. Then record, ingest and audit it:

```bash
uv run python -m robustnids provenance record data/raw/unsw_nb15 --dataset unsw_nb15 --source-url https://research.unsw.edu.au/projects/unsw-nb15-dataset
uv run python -m robustnids data ingest --dataset unsw_nb15
uv run python -m robustnids data audit --dataset unsw_nb15
```

## Adding a new dataset

After downloading, record provenance before doing anything else with the files:

```bash
uv run python -m robustnids provenance record data/raw/<dataset> --dataset <dataset> --source-url <official-download-url>
```
