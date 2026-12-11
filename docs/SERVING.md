# Inference service and dashboard (Milestone 9)

**Status:** Accepted (11 December 2026); see
[decision 0010](decisions/0010-served-model-and-model-files.md).

The research pipeline answers questions about detectors; this milestone puts one
detector behind an interface that another program, or a person, can use: a small HTTP
service that scores flow records, and a dashboard for exploring the results and the
detector's behaviour under the threat model. It is a demonstration of a deployable
component with traceable provenance, not a production intrusion detection system: it
scores flow records already produced by CICFlowMeter, and does not capture traffic.

## 1. Which detector is served

**Proposed decision 1: the random forest trained with perturbation augmentation (D2) on
CIC-IDS2017's behavioural features, seed 42, exactly as in run E05c.** From the
[defence comparison](RESULTS.md#rq4-and-rq5-the-defences-on-every-axis) it is the best
all-round detector the study produced: recall 1.000 without attack and under the full
attack budget, 0.998 under attack at a 0.1% false-positive rate, and the best mean
recall on unseen attack families (0.81), for 42 ms per 10,000 flows.

Alternatives:

- **XGBoost with augmentation:** as robust to the attack and with a far smaller model
  file, but 0.50 on unseen families. The fallback if the random forest's file is too
  large to distribute (section 2).
- **A UNSW-NB15 detector:** the evasion attack and the defences were not evaluated on
  that dataset, so there would be less to show about it.

The served detector inherits every limitation in [RESULTS.md](RESULTS.md); the model
card repeats the relevant ones, above all that its recall on later days is 0.06.

## 2. How the model file is built and trusted

A model file is an output, like a run record: built by a command from a clean commit,
never edited, and never committed to Git.

- `robustnids model build configs/serving/random_forest_augmented.toml` trains the
  detector from the committed configuration, data and split, exactly as the experiment
  run did, and writes to `models/<name>/`:
  - `model.joblib`: the fitted pipeline (preprocessing and classifier);
  - `model_card.json`: the commit, data hash, configuration, feature list, the frozen
    thresholds (1% and 0.1% false-positive rate on validation traffic, and the D4
    review threshold at 6%), test metrics, training time, file size, the model file's
    SHA-256, and known limitations.
- **Verification, twice.** The build refuses to run from a working tree with
  uncommitted changes, or against a run record that was. It then compares the
  retrained run with the E05c record for the same seed (partition sizes, added
  training flows, every threshold and every test confusion count) and stops on any
  difference. Finally it loads the saved file back, scores the test partition through
  the same code the service uses, and requires the same alert, strict-alert and review
  counts as the record; if they differ, it deletes the model card, so nothing loadable
  is left behind.
- **Deterministic scores.** scikit-learn's random forest adds its trees' probabilities
  in whatever order its threads finish, so the same flow can score differently in the
  last bit from one call to the next, and a flow sitting exactly on a threshold could
  flip. The loaded forest therefore scores on one thread, and a score within 1e-9 of a
  threshold counts as equal to it.
- **Loading.** joblib files can execute code when loaded. The service loads a model
  only if its SHA-256 matches the model card next to it and the installed numpy,
  pandas, scikit-learn, XGBoost and PyTorch versions match the build's;
  `robustnids model check models/<name>` runs the same checks without loading the
  file. The hash protects against a corrupted or replaced file, not a forged card, so
  model files must only come from a build or the project's own release.
- **Distribution.** The file is attached to a GitHub release in Milestone 10, with its
  hash, rather than committed. If it is larger than about 100 MB, XGBoost with
  augmentation is served instead and the choice is recorded. The built random forest
  is 2.1 MB compressed, so it is served.

## 3. The service

A FastAPI application, run locally with `robustnids serve`, listening on 127.0.0.1 by
default, with interactive documentation at `/docs`:

| Endpoint | Returns |
|---|---|
| `GET /health` | Status, model name and commit |
| `GET /model` | The model card |
| `POST /score` | For each flow: the attack score, `alert` (above the 1% threshold), `strict_alert` (above the 0.1% threshold) and `review` (above the review threshold) |

- **Input:** `{"flows": [...]}`, a list of 1 to 10,000 flow records, each with exactly
  the 81 behavioural features named in the model card, as numbers or `null`. Missing or
  unknown fields, text or boolean values, and empty or oversized batches are rejected
  with a 422 response whose `detail` names the flow and field. Infinite values, which
  CICFlowMeter produces for zero-duration rates, are sent as `null` (or JSON's
  non-standard `Infinity`) and handled as missing, as in training.
- **Output:** the model name and commit, the number of flows, the time spent scoring,
  and one result per flow in request order.
- **No authentication:** the service is for local use. A deployment would add
  authentication, TLS, rate limits and request logging, and would have to monitor the
  false-alarm rate, which this model's results show drifts on later traffic.
- **Measured, not assumed:** each response reports the time spent scoring, and a
  real-data test scores 10,000 flows through the service and reports the time taken.

## 4. The dashboard

A Streamlit app, run with `robustnids dashboard` on http://127.0.0.1:8501, with three
pages:

1. **Results:** the experiments' run records as charts with tables beside them:
   recall by model and split (E02, E07), recall on each held-out family (E03, E06,
   E08), recall under every slowdown and padding budget (E04, E05), and every defence
   on every axis. Bars are means over seeds, with the range across seeds. It reads
   `reports/` and `configs/` only, so it works without the datasets or the service.
2. **Score flows:** scores a CSV of flow records through the service, in batches of up
   to 10,000, and shows how many flows raise each flag, the score distribution and,
   if the file is labelled, the share of each family flagged (detection for attacks,
   false alarms for benign traffic). `robustnids model sample` writes such a file from
   the served split's test partition into `data/samples/`, which is not committed; each
   attack family is capped (200 flows by default, with 2,000 benign), so shares
   describe the sample, not the dataset.
3. **Evade:** choose a malicious flow from the sample, slow it down and pad it with
   sliders, and see its score and flags change, with a heatmap of its score under every
   perturbation in the attack grid and the cheapest perturbation that avoids an alert.
   Every perturbed flow is recomputed by the threat model's code and checked by the
   constraint validator; perturbations the threat model does not allow for the flow
   are shown as such, not approximated.

Charts use a fixed colour per model, checked for colour-vision deficiency in light and
dark themes, and every chart's data is also available as a table.

## 5. Dependencies and tests

- FastAPI, Uvicorn and Streamlit are an optional `serve` extra, so the research
  pipeline can be installed without them; the development environment (`uv sync`)
  includes them.
- Tests use small models trained on the synthetic fixtures: schema validation (every
  rejection case), threshold logic, the hash check refusing a changed file, model-card
  contents, the client against a running service, the evasion grid against the
  threat model's code, and each dashboard page through Streamlit's testing API. Where
  a built model is present, real-data tests check its card against the E05c record and
  score 10,000 real flows through the service.

## 6. Decisions

Accepted at review on 11 December 2026 and recorded in
[decision 0010](decisions/0010-served-model-and-model-files.md):

1. Serve the random forest with perturbation augmentation (section 1).
2. Build model files from a clean commit, verify them against E05c, load them only after
   a hash check, and distribute them as release assets, not Git files (section 2).
3. A local-only JSON API with the three endpoints above (section 3).
4. A dashboard with the three pages above (section 4).
