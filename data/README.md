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

## Adding a new dataset

After downloading, record provenance before doing anything else with the files:

```bash
uv run python -m robustnids provenance record data/raw/<dataset> --dataset <dataset> --source-url <official-download-url>
```
