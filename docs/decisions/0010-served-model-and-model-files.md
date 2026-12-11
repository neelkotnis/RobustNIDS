# 0010: The served model and how model files are built and trusted

**Status:** Accepted (11 December 2026)

## Context

Milestone 9 puts one detector behind an HTTP service and a dashboard
([SERVING.md](../SERVING.md)). Three questions had to be settled before any code:
which of the study's models to serve, how to make sure the served model is the one the
reported results describe, and how to store and load a model file safely.

The [defence comparison](../RESULTS.md#rq4-and-rq5-the-defences-on-every-axis) ranks
the candidates. The random forest trained with perturbation augmentation (D2) has
recall 1.000 with and without the attack at a 1% false-positive rate, 0.998 under
attack at 0.1%, the best mean recall on held-out families (0.81), and scores 10,000
flows in 42 ms. XGBoost with augmentation is as robust to the attack but reaches 0.50
on held-out families. No model detects attacks on later days (at most 0.14), so this
cannot decide the choice.

A random forest's file can be large, and joblib files run code when loaded.

## Decision

1. **Serve E05c's random forest for seed 42** (time-block split, behavioural features,
   augmentation), defined in `configs/serving/random_forest_augmented.toml`. Its flags
   use the thresholds frozen in that run: alert at 1%, strict alert at 0.1%, review at
   the D4 threshold for 6%.
2. **Model files are build outputs, never committed.** `robustnids model build`
   retrains the run from a clean commit and must reproduce its run record exactly:
   partition sizes, added training flows, thresholds and every test confusion count.
   The saved file is then loaded back and must give the same test counts through the
   service's own scoring code. The model card records the commit, data hash,
   configuration, thresholds, test metrics, library versions, limitations and the
   file's SHA-256.
3. **Model files are loaded only after checks.** The file's SHA-256 must match the
   card, and the installed library versions must match the build's.
4. **Scores are deterministic.** The loaded random forest scores on one thread, and a
   score within 1e-9 of a threshold counts as equal to it (SERVING.md, section 2).
5. **Distribution** is a GitHub release asset with its hash (Milestone 10). If the
   random forest's file exceeds about 100 MB, XGBoost with augmentation is served
   instead, and this record is amended.

## Consequences

- The service can always name the commit and run record behind every score it gives,
  and a model that cannot reproduce its record is never saved.
- Building needs the processed dataset and splits, so only someone with the data can
  produce a model file; everyone else uses the released file and `robustnids model
  check`.
- Single-threaded scoring is slower than the 42 ms per 10,000 flows measured in the
  experiments; the service reports its own timing rather than reusing that figure.
- A hash in a card next to the file detects corruption and accidental replacement, not
  a deliberately forged card. The documentation says model files must come only from a
  build or the project's release.
