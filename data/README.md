# Data directory

Datasets are not committed to Git: they are large and come with their own terms of use.
Download them only from the official sources listed in the project documentation.

```
data/
├── raw/<dataset>/        Original downloads, never modified (ignored by Git)
├── manifests/<dataset>.json
│                         SHA-256 provenance manifests (committed)
└── processed/            Pipeline outputs (ignored by Git)
```

After downloading, record provenance before doing anything else with the files:

```bash
uv run python -m robustnids provenance record data/raw/<dataset> --dataset <dataset> --source-url <official-download-url>
```

If a verification ever reports modified, missing or unexpected files, stop and
re-download rather than continuing with altered data.
