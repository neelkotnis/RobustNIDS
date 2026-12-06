# 0006: Model training conventions and experiment run records

**Status:** Accepted (6 December 2026)

## Decision

1. **Every model is preprocessing plus a classifier in one scikit-learn pipeline**, so
   preprocessing is always fitted on exactly the training partition.
2. **Class imbalance is handled identically for every model** with balanced sample
   weights (benign and attack flows carry equal total weight). No resampling, so no
   synthetic flows are created.
3. **Alert thresholds come from validation benign flows** at target false-positive
   rates of 1% and 0.1%, and are frozen before the test partition is scored. A test
   checks that changing only test flows leaves the thresholds unchanged.
4. **Hyperparameters are fixed, documented defaults in Milestone 4**
   (`robustnids.models.registry`). Selection on validation data across a small grid is
   part of Milestone 5, where results are also repeated over several seeds.
5. **The MLP's early stopping holds out 10% of the training rows**, never the split's
   validation partition, which stays reserved for thresholds. These rows are chosen at
   random, so near-duplicate flows can sit on both sides; early stopping may therefore
   stop later than ideal, which can only make the MLP fit the training data more
   closely, not leak test information.
6. **Experiments are recorded as JSON run records in `reports/experiments/<id>/`**,
   not in MLflow. Each record holds the configuration, git commit and whether the
   working tree had uncommitted changes, the source data hash, split parameters,
   library versions, timings and all metrics. Records are plain files, so every
   reported number is reviewable in a pull request and reproducible from a commit
   without running a tracking server. MLflow can be added later as an export if an
   interactive comparison view becomes useful.
7. **PyTorch is installed from PyPI.** On Windows and macOS this is a CPU-only build;
   on Linux it includes NVIDIA CUDA libraries (about 3 GB) that the CPU-only MLP does
   not use. The PyTorch CPU index would avoid that download but is not reachable from
   every development environment used here; the trade-off can be revisited.

## Consequences

Milestone 4 results describe default configurations. They establish the pipeline
and a first comparison between models, not tuned performance.
