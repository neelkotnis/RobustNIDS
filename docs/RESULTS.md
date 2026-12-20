# Results

Interpretation of the generated results, experiment by experiment. Every figure comes
from a generated summary or run record under `reports/`; regenerate rather than edit.

Contents: [E01](#e01-baseline-detection-on-the-time-block-split) baseline models ·
[E02](#e02-the-same-models-under-four-evaluation-protocols-rq1) evaluation protocols ·
[E03](#e03-attack-families-never-seen-in-training-rq2) unseen attack families ·
[E04](#e04-constrained-evasion-by-slowing-and-padding-rq3) constrained evasion ·
[E05](#e05-defences-against-the-same-attack-rq4-rq5) defences under attack ·
[E06](#e06-the-defences-on-unseen-families-and-later-days-rq4-rq5) defences on unseen
families · [RQ4 and RQ5](#rq4-and-rq5-the-defences-on-every-axis) all defences compared ·
[E07](#e07-evaluation-protocols-on-unsw-nb15-rq1) and
[E08](#e08-unseen-families-and-a-later-run-on-unsw-nb15-rq2) UNSW-NB15 ·
[comparison](#unsw-nb15-against-cic-ids2017) of the two datasets ·
[E10–E12](#e10e12-controls-for-the-first-version-of-the-paper-rq2-rq4-rq5) controls

## E01: baseline detection on the time-block split

Source: `reports/experiments/E01/summary.md` (commit `35c1981`, one seed). Thresholds
were set on validation benign flows for a 1% false-positive rate, then frozen.

| Model | PR-AUC | Recall at 1% FPR | Recall, unseen vectors | False positives per 10k benign | Fit time |
|---|---|---|---|---|---|
| Logistic regression (NumPy, Newton) | 0.981 | 0.914 | 0.862 | 122 | 46 s |
| Logistic regression (scikit-learn) | 0.979 | 0.911 | 0.858 | 121 | 119 s |
| Random forest | 1.000 | 1.000 | 1.000 | 111 | 141 s |
| XGBoost | 1.000 | 1.000 | 1.000 | 97 | 71 s |
| MLP | 0.999 | 0.994 | 0.990 | 90 | 160 s |

What this shows:

1. **Known attack families are easy to detect on this dataset.** Tree ensembles catch
   essentially every test attack at a 1% false-positive rate, consistent with recent
   work on the corrected release (Zaro, arXiv:2611.00713, reports 99.9–100% for
   known attacks).
2. **This is not exact-copy memorisation.** Recall is almost unchanged on test flows
   whose exact feature vector never occurs in training.
3. **It is not evidence of generalisation either.** The time-block split keeps whole
   five-minute blocks apart, but one attack campaign spans many blocks, so training
   and test contain different flows of the same campaigns. Generalisation to unseen
   attack families and to later days is measured in E02 and E03.
4. **Linear models struggle with several families.** Both logistic regressions miss
   botnet and web attacks at this operating point and catch about 64% of DoS. With
   25 botnet and 18 web-attack test flows, those two figures are indicative only.
5. **Thresholds transfer approximately.** Realised false-positive rates on test range
   from 0.90% to 1.22% against the 1% target, so validation and test benign traffic
   differ slightly.
6. **Prediction cost is small.** Scoring 10,000 flows takes 32–42 ms for every model on
   an 8-thread laptop CPU.

The from-scratch NumPy logistic regression initially under-performed scikit-learn's;
training diagnostics traced this to an unconverged optimiser, fixed in
[decision 0007](decisions/0007-newton-method-for-numpy-logistic-regression.md).

Limitations: a single seed, default hyperparameters (decision 0006), and one split.

## E02: the same models under four evaluation protocols (RQ1)

Source: `reports/experiments/E02/` (commit `75313ab`; seeds 42, 43 and 44, each
selecting both the split and the model's randomness; 48 runs). Every model keeps one
fixed configuration across all splits (decision 0008). Cells give the mean over seeds
and, where seeds differ, the range.

Recall at a 1% false-positive rate:

| Split | Logistic regression | Random forest | XGBoost | MLP |
|---|---|---|---|---|
| Random | 0.993 (0.993–0.994) | 1.000 | 1.000 | 1.000 |
| Duplicate-grouped | 0.993 (0.992–0.994) | 1.000 | 1.000 | 1.000 |
| Time-block | 0.965 (0.911–0.993) | 1.000 | 1.000 | 0.998 (0.994–1.000) |
| Day-forward | 0.002 (0.000–0.002) | 0.137 (0.106–0.190) | 0.058 (0.008–0.157) | 0.000 (0.000–0.001) |

What this shows:

1. **Removing exact duplicates changes nothing.** In the random split about 45% of
   test attack flows have an exact copy in training; in the duplicate-grouped split
   none do. Recall is the same to three decimals. Exact copies were not what made the
   random split easy: other flows from the same attack campaigns are enough.
2. **Splitting by time block does not make known attacks harder for the tree models
   either.** Only logistic regression varies, from 0.911 to 0.993 depending on the
   seed. E01 reported 0.911 from seed 42 alone, the lowest of the three: a single seed
   would have understated this model.
3. **Training on Monday–Tuesday and testing on Wednesday–Friday collapses detection.**
   No model detects more than 19% of attacks at a 1% false-positive rate. This split
   measures two things at once and cannot separate them: the only attacks in the
   training days are FTP and SSH brute force, which does not occur in the test days,
   so every test attack belongs to a family the model has never seen.
4. **Some models rank the new attacks as less suspicious than normal traffic.** On
   the day-forward split, ROC-AUC is 0.04–0.11 for the MLP and 0.35–0.48 for logistic
   regression, below the 0.5 of random guessing. These models do not merely miss the
   new attacks; they score them as more benign than benign traffic.
5. **Benign traffic from later days does not break the thresholds.** On the
   day-forward split the realised false-positive rate on Wednesday to Friday stays
   between 0.46% and 1.30% against the 1% target. The failure is on the attack side.
6. **A good ranking does not mean a usable detector.** XGBoost on the day-forward
   split reaches ROC-AUC 0.74–0.85 but detects at most 16% of attacks at a 1%
   false-positive rate. This is why recall at a fixed false-positive rate is the
   primary metric here.
7. **False alarms are not spread evenly across days.** In the random,
   duplicate-grouped and time-block splits, logistic regression flags 1.4–2.6% of
   Thursday's benign flows and the MLP 1.6–2.7% of Friday's, against a 1% target. An
   analyst would see alert volume roughly double on those days.

The seed-42 runs reproduce E01 exactly: the four models' time-block confusion matrices
are identical, although E01 ran at a different commit. Random forest's ranking metrics
differ only in the ninth decimal place, because its trees' votes are averaged in
parallel and floating-point addition order varies.

## E03: attack families never seen in training (RQ2)

Source: `reports/experiments/E03/` (commit `75313ab`; seeds 42, 43 and 44; 72 runs).
Each split removes one attack family from training and validation entirely; the test
set holds that family plus benign test traffic. Cells give recall at a 1%
false-positive rate for seeds 42 / 43 / 44, because the seeds disagree too much for a
mean to be meaningful.

| Held-out family | Test attacks (share of test) | Logistic regression | Random forest | XGBoost | MLP |
|---|---|---|---|---|---|
| DDoS | 95,144 (27–29%) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.94 / 0.99 / 1.00 |
| DoS | 171,634 (40–42%) | 0.02 / 0.02 / 0.02 | 0.99 / 1.00 / 0.99 | 0.99 / 1.00 / 0.98 | 0.80 / 0.29 / 0.19 |
| Brute force | 6,933 (2.7–2.8%) | 0.00 / 0.00 / 0.00 | 0.59 / 0.58 / 0.58 | 0.16 / 0.56 / 0.57 | 0.50 / 0.00 / 0.57 |
| Botnet | 736 (0.29–0.31%) | 0.00 / 0.00 / 0.00 | 0.43 / 0.74 / 0.98 | 0.66 / 0.87 / 0.00 | 0.03 / 0.82 / 0.00 |
| Web attack | 104 (0.04%) | 0.00 / 0.04 / 0.07 | 0.25 / 0.55 / 0.44 | 0.12 / 0.43 / 0.77 | 0.00 / 0.09 / 0.08 |
| Port scan | 230,833 (48–49%) | 0.00 / 0.00 / 0.00 | 0.35 / 0.35 / 0.02 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

Attempted flows count as benign (decision 0004), so each held-out family's own
Attempted flows stay in training as benign traffic. For botnet (4,067 Attempted
against 736 effective flows) and web attacks (1,952 against 104) this is large, so
those two rows partly measure the labelling rather than novelty; E12 repeats them
with Attempted flows removed. DDoS and port scans have none, brute force 39 and DoS
5,876 against 171,634, so those four rows are the cleaner tests
([counts](../reports/paper/tables.md)).

What this shows:

1. **Whether a new family is detected depends mostly on the family.** DDoS is caught
   by every model even though none saw it, and DoS by both tree ensembles; both may
   resemble the denial-of-service traffic that remains in training, though we have
   not tested that. Port scans are missed by almost every model.
2. **Results depend heavily on the seed.** XGBoost detects 66% and 87% of held-out
   botnet flows with two seeds and 0.1% with the third. The 95% Wilson intervals for
   those runs (0.63–0.70, 0.84–0.89 and 0.00–0.01) do not overlap, so this is not
   test-set sampling noise: the training data and model randomness decide the
   outcome. Three seeds are not enough to rank the models on unseen families.
   Random forest is the only model whose recall stays above 2% for every family and
   seed, and the most consistent on brute force (0.58–0.59).
3. **At a 0.1% false-positive rate, new families are almost invisible.** Apart from
   DDoS and DoS, the best recall any model reaches with any seed is 0.555 for brute
   force, 0.067 for web attacks, 0.024 for botnet and 0.002 for port scans.
4. **The below-chance ranking from E02 appears again.** On held-out port scans the
   MLP's ROC-AUC is 0.01–0.02; on held-out brute force logistic regression's is
   0.08–0.31. We have not yet investigated why.
5. **Ranking metrics again overstate operational value.** XGBoost ranks held-out
   port scans well (ROC-AUC 0.90–0.95) yet detects at most 0.4% of them at a 1%
   false-positive rate. PR-AUC must be compared with each test set's attack share,
   which ranges from 0.04% (web attacks) to 49% (port scans).

Caveats specific to this experiment:

- Flows from an attack tool that never reached the target (labelled Attempted) stay
  in training as benign traffic (decision 0004). For botnet, 4,067 such flows
  outnumber the 736 effective ones and may teach models that botnet traffic is
  normal.
- Web attacks (104 flows) and botnet (736) are small; the per-run Wilson intervals
  in each record should accompany any figure quoted for them.
- Heartbleed (11 flows) and infiltration (36) are never held out; they are too small
  to evaluate (decision 0004).

The first attempt at E03 was stopped after eight runs: those runs were flagged as
having uncommitted changes, although the only change was E02's new result files. Those
records were discarded, and the complete rerun reported here started from a clean tree
at the same commit as E02. Commit `225e742` makes the runner ignore result files
when checking for uncommitted changes.

## E04: constrained evasion by slowing and padding (RQ3)

Source: `reports/experiments/E04/` (commit `0658ff3`; time-block split; seeds 42, 43 and
44; 12 runs). The attacker follows [the threat model](THREAT_MODEL.md): every gap
between packets slowed by a factor up to 10, and up to 1,024 bytes of padding per data
packet, with every affected feature recomputed exactly and checked by the constraint
validator (0 of the perturbed flows failed it). For each of the 68,182–88,823
malicious test flows, all 72 grid settings were tried, and the attacker keeps the best
one: unlimited queries to the detector's score, so these are worst cases for the
defender. The no-attack numbers reproduce E02's time-block runs exactly, threshold for
threshold and alert for alert.

Robust recall (share of malicious flows still detected) at a 1% false-positive rate,
mean over seeds (range):

| Model | No attack | Slowed 10× | Padded 1,024 B | Full budget |
|---|---|---|---|---|
| Logistic regression | 0.965 (0.911–0.993) | 0.783 (0.670–0.868) | 0.679 (0.464–0.805) | 0.491 (0.227–0.668) |
| Random forest | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 (0.999–1.000) |
| MLP | 0.998 (0.994–1.000) | 0.976 (0.966–0.991) | 0.991 (0.982–0.998) | 0.968 (0.953–0.988) |

At the full budget, per family, for seeds 42 / 43 / 44:

| Model | Brute force | DoS | DDoS | Port scan | Botnet | Web attack |
|---|---|---|---|---|---|---|
| Logistic regression | 0.51 / 0.79 / 0.02 | 0.27 / 0.80 / 0.68 | 0.02 / 0.05 / 0.05 | 0.39 / 0.54 / 0.55 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| Random forest | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| XGBoost | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| MLP | 0.42 / 0.95 / 0.01 | 0.96 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.93 / 0.97 / 0.93 | 0.16 / 0.32 / 0.19 | 1.00 / 1.00 / 1.00 |

What this shows:

1. **The tree ensembles are not evaded at a 1% false-positive rate.** Random forest and
   XGBoost detect at least 99.9% of attacks under the full budget in every seed; only
   24–49 of 68,182–88,823 flows evade. At the stricter 0.1% rate, a 10× slowdown cuts
   their port-scan detection to about 0.58–0.61 in two of three seeds, and overall
   recall to 0.90–0.91 on average.
2. **Logistic regression is evaded, mostly by padding.** Its recall falls from 0.965 to
   0.491 at the full budget and to 0.216 at the 0.1% rate. Padding 1,024 bytes per data
   packet takes DDoS from 0.998 to 0.016–0.051; the median cheapest evasion pads
   128–512 bytes. Port scans are evaded by slowing instead: a 10× slowdown takes them
   from 0.993 to 0.39–0.55.
3. **The MLP looks robust on average but loses two families.** Brute force is evaded by
   256 bytes or more of padding in a way that depends entirely on the seed: 0.42, 0.95
   and 0.01 of flows still detected, with non-overlapping 95% Wilson intervals
   (0.39–0.45, 0.94–0.96, 0.01–0.03), the same seed sensitivity seen in E03. Botnet
   needs both levers: a 10× slowdown with 32–512 bytes of padding leaves 0.16–0.32
   detected, on 25–200 test flows per seed (95% intervals 0.06–0.35, 0.25–0.38 and
   0.13–0.27).
4. **Each family has its own lever.** Padding evades brute force, DoS and DDoS; slowing
   evades port scans, which have no payload to pad; botnet needs both.
5. **One setting per family is almost as good as tuning every flow.** The best single
   setting for a whole family leaves robust recall within a few points of the per-flow
   attack: for logistic regression on DDoS, 1,024 bytes of padding on every flow leaves
   0.016–0.053 detected, against 0.016–0.051 with per-flow tuning. The realistic
   attacker, who cannot tune each connection, is nearly as effective as the idealised
   one.
6. **Every family is within reach.** At least one setting can perturb 99.7% or more of
   the malicious test flows of every family, so the trees' robustness is not an
   artefact of flows the attacker could not touch.

Caveats specific to this experiment:

- "Robust" means robust to these two changes. The trees may rely on features the threat
  model keeps fixed, such as packet counts, flags, header lengths and window sizes;
  that has not been tested yet. An attacker able to add packets or change flags is
  outside the threat model.
- The budget has a cost the results do not price: a 10× slowdown cuts an attack's
  throughput to a tenth, and whether each attack still works at that pace is not
  tested (threat model, section 10).
- Padding depends on assumption A13, which the data supports but does not prove.
- Botnet (25–200 test flows per seed) and web attacks (14–22) are small; logistic
  regression detects neither even without an attack.
- The attacker has unlimited queries; the transfer setting, in which the attacker
  attacks a substitute model, was not run.

## E05: defences against the same attack (RQ4, RQ5)

Source: `reports/experiments/E05a/` to `E05d/` (commit `1af8b61`; time-block split; seeds
42, 43 and 44; 48 runs). Each model is trained with one defence from
[the defence design](DEFENCES.md) and then attacked again with the full E04 grid search
against the defended model itself: the attacker still tries all 72 settings on every
malicious test flow and keeps the best, so a defence cannot look robust merely by
making the attack harder to compute. E05a, with no defence, reproduces E04 exactly,
and the base models of adversarial training match E05a; 0 perturbed flows, in training
or in the attack, failed the constraint validator.

- **D1, adversarial training:** about 65,400–66,000 perturbed training attacks added to
  1.41–1.51 million training flows, each the setting the undefended model scored lowest.
- **D2, perturbation augmentation:** the same training attacks, each with one setting
  drawn at random from those allowed.
- **D3, feature hardening:** only the 45 features no allowed perturbation can change.

Robust recall at a 1% false-positive rate, mean over seeds (range):

| Model | Defence | No attack | Full budget |
|---|---|---|---|
| Logistic regression | None | 0.965 (0.911–0.993) | 0.491 (0.227–0.668) |
| Logistic regression | D3 hardening | 0.827 (0.640–0.928) | 0.827 (0.640–0.928) |
| Logistic regression | D2 augmentation | 0.969 (0.933–0.991) | 0.811 (0.668–0.903) |
| Logistic regression | D1 adversarial training | 0.973 (0.937–0.991) | 0.956 (0.907–0.984) |
| MLP | None | 0.998 (0.994–1.000) | 0.968 (0.953–0.988) |
| MLP | D3 hardening | 0.987 (0.962–0.999) | 0.987 (0.962–0.999) |
| MLP | D2 augmentation | 0.996 (0.988–1.000) | 0.995 (0.988–0.999) |
| MLP | D1 adversarial training | 0.989 (0.968–1.000) | 0.989 (0.968–0.999) |

Random forest and XGBoost stay at 1.000 (lowest seed 0.999) with or without a defence.
At the stricter 0.1% false-positive rate, where E04 found the trees weaker:

| Model | Defence | No attack | Full budget |
|---|---|---|---|
| Random forest | None | 0.997 (0.992–1.000) | 0.901 (0.829–0.991) |
| Random forest | D3 / D2 / D1 | 0.997 / 0.998 / 0.998 | 0.997 / 0.998 / 0.997 |
| XGBoost | None | 0.999 (0.998–1.000) | 0.911 (0.843–0.997) |
| XGBoost | D3 / D2 / D1 | 0.998 / 0.999 / 1.000 | 0.998 / 0.999 / 0.999 |
| MLP | None | 0.994 (0.983–0.999) | 0.805 (0.737–0.865) |
| MLP | D3 / D2 / D1 | 0.981 / 0.985 / 0.983 | 0.981 / 0.983 / 0.983 |
| Logistic regression | None | 0.916 (0.836–0.958) | 0.216 (0.075–0.315) |
| Logistic regression | D3 / D2 / D1 | 0.253 / 0.889 / 0.737 | 0.253 / 0.324 / 0.324 |

D4, review thresholds: robust recall at the full budget when flows above a lower
threshold are sent to review, which adds 1% or 5% of benign traffic to the review load
(alerts stay at the 1% threshold):

| Model | Defence | Alerts only | + 1% review | + 5% review |
|---|---|---|---|---|
| Logistic regression | None | 0.491 | 0.633 (0.370–0.812) | 0.805 (0.553–0.932) |
| Logistic regression | D1 adversarial training | 0.956 | 0.976 (0.944–0.992) | 0.984 (0.960–0.996) |
| MLP | None | 0.968 | 0.984 (0.970–0.998) | 0.993 (0.987–0.999) |
| MLP | D2 augmentation | 0.995 | 0.996 (0.990–1.000) | 0.998 (0.996–1.000) |

What this shows:

1. **For the trees and the MLP, any of the three defences closes the gap the attack
   opened.** At the 0.1% rate, the trees' full-budget recall rises from about 0.90 to at
   least 0.997, and the MLP's from 0.805 to 0.981–0.983, with no measurable loss of
   clean recall for the trees. The port-scan weakness of E04 is gone: 0.998–1.000 in
   every seed under every defence for both trees, against 0.58–0.61 in two seeds without
   one.
2. **The cheap defences do as well as adversarial training there.** Augmentation adds
   about 3 seconds of preparation and uses no model; hardening trains and predicts
   faster. Adversarial training adds about 100–200 seconds per model (a second training
   run and an attack on the training set) and buys nothing more for these three models.
3. **Logistic regression needs adversarial training.** Only D1 brings it near its clean
   recall under attack at the 1% rate (0.956 against 0.973); augmentation reaches 0.811
   and hardening 0.827. Hardening costs it 14 points of clean recall and all of its
   brute-force detection (0.00 in every seed), because the features it keeps cannot
   separate brute force linearly. At the 0.1% rate no defence rescues it: 0.324 at
   best, and adversarial training lowers its clean recall from 0.916 to 0.737.
4. **Hardening is exactly as robust as it is accurate.** Its no-attack and full-budget
   numbers are identical in every run, as they must be when no feature it uses can be
   perturbed. This confirms the invariant feature set is complete for the threat model,
   and also shows the price: the defence's quality is whatever the remaining 45
   features can carry.
5. **The MLP's lost families come back.** Botnet, which only 0.16–0.32 of flows survived
   in E04, is detected at 0.975–1.000 under every defence, and brute force at
   0.98–1.000 instead of 0.01–0.95. What remains of the MLP's gap is clean recall, not
   evasion: with D1 and D3, its DoS recall in seed 42 drops from 0.975 to 0.84–0.86
   without any attack.
6. **Review thresholds help the undefended linear model, but a defence helps more.**
   Sending a further 5% of benign traffic to review raises undefended logistic
   regression from 0.491 to 0.805 under attack, still below adversarial training with
   alerts alone (0.956), which costs no extra review. This assumes the attacker also
   minimises the score below the review threshold.
7. **Calibration does not help.** Without a defence, isotonic calibration on validation
   leaves the mean test Brier score at 0.012 for logistic regression and 0.002–0.004
   for the others. In seed 42 it makes the trees and the MLP slightly worse (for
   example 0.0107 to 0.0124 for the random forest), presumably because that seed's
   validation blocks differ more from its test blocks. Since calibration cannot change
   which flows are flagged, it does not affect any recall above.

Caveats specific to this experiment:

- These are defences against the attack they were designed with, evaluated on the same
  time-block split. Whether they still help on families and days not seen in training
  is E06.
- The random forest's review thresholds are coarse: its scores take few distinct
  values, so except with hardening the "5% review" threshold flags only 2.7–3.9% of
  benign test traffic in total instead of about 6%. Its recall is 1.000 either way.
- Logistic regression detects at most 0.045 of botnet or web-attack flows even without
  an attack, in every seed and with every defence, so its scores on those families say
  nothing about the defences.
- Adversarial training is one round against the undefended model. A defended model
  attacked again could have new weak spots that a second round would find; the re-attack
  above found few, but the grid is the only attack tried.

## E06: the defences on unseen families and later days (RQ4, RQ5)

Source: `reports/experiments/E06a/` to `E06d/` (commit `1af8b61`; the six
leave-one-family-out splits and the day-forward split; seeds 42, 43 and 44; 336 runs).
The same four configurations as E05, without the attack: does a defence built for
evasion also help, or hurt, on attacks the model has never seen? Adversarial training
and augmentation perturb only the attacks in each training partition, so a held-out
family is never seen, perturbed or not. E06a reproduces E03 and the day-forward runs
of E02: the same confusion counts at both of their thresholds in all 84 runs (see
the reproducibility note below).

Recall of the held-out family at a 1% false-positive rate, seeds 42 / 43 / 44, for the
random forest:

| Held-out family | None | D3 hardening | D2 augmentation | D1 adversarial training |
|---|---|---|---|---|
| DDoS | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| DoS | 0.99 / 1.00 / 0.99 | 0.98 / 0.99 / 0.99 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Brute force | 0.59 / 0.58 / 0.58 | 0.57 / 0.57 / 0.62 | 0.86 / 0.58 / 0.99 | 0.99 / 0.57 / 0.62 |
| Botnet | 0.43 / 0.74 / 0.98 | 0.06 / 0.03 / 0.06 | 0.94 / 0.96 / 0.19 | 0.85 / 0.87 / 0.97 |
| Web attack | 0.25 / 0.55 / 0.44 | 0.04 / 0.09 / 0.26 | 0.87 / 0.99 / 0.97 | 0.91 / 0.97 / 0.86 |
| Port scan | 0.35 / 0.35 / 0.02 | 0.01 / 0.01 / 0.41 | 0.36 / 0.76 / 0.09 | 0.35 / 0.36 / 0.40 |

Across all six held-out families and three seeds (18 runs per model), the number of
runs in which a defence raised (+) or lowered (−) recall by at least 0.10 against the
undefended model with the same seed, and the mean recall over the 18 runs:

| Model | None | D3 hardening | D2 augmentation | D1 adversarial training |
|---|---|---|---|---|
| Logistic regression | 0.18 | +3 / −3, 0.10 | +3 / −1, 0.26 | +3 / −1, 0.25 |
| Random forest | 0.66 | +1 / −8, 0.48 | +8 / −1, 0.81 | +7 / −0, 0.82 |
| XGBoost | 0.56 | +0 / −6, 0.38 | +2 / −4, 0.50 | +1 / −4, 0.51 |
| MLP | 0.35 | +5 / −2, 0.40 | +4 / −4, 0.39 | +5 / −4, 0.39 |

Recall on the day-forward split (trained on Monday and Tuesday, tested on Wednesday to
Friday) at a 1% false-positive rate, mean over seeds (range):

| Model | None | D3 hardening | D2 augmentation | D1 adversarial training |
|---|---|---|---|---|
| Logistic regression | 0.002 (0.000–0.002) | 0.055 (0.001–0.161) | 0.003 (0.000–0.004) | 0.002 (0.000–0.004) |
| Random forest | 0.137 (0.106–0.190) | 0.010 (0.004–0.017) | 0.063 (0.011–0.121) | 0.073 (0.051–0.100) |
| XGBoost | 0.058 (0.008–0.157) | 0.065 (0.010–0.175) | 0.010 (0.008–0.012) | 0.009 (0.008–0.010) |
| MLP | 0.000 (0.000–0.001) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) |

What this shows:

1. **Feature hardening trades unseen-family detection for evasion robustness.** The
   invariant features that make it immune to the attack are not enough to recognise
   new families: the random forest's held-out botnet recall falls from 0.43–0.98 to
   0.03–0.06 and its web-attack recall from 0.25–0.55 to 0.04–0.26; XGBoost loses at
   least 0.10 in 6 of 18 runs and gains in none. The slowed and padded features it
   drops are evidently what lets the trees generalise to new families. The exception
   is the MLP, whose held-out DoS recall rises from 0.19–0.80 to 0.82–0.93.
2. **Augmentation and adversarial training make the random forest generalise better.**
   Recall on held-out web attacks rises from 0.25–0.55 to 0.86–0.99 in every seed
   (95% Wilson intervals 0.18–0.34 without a defence and 0.78–0.91 at worst with
   one, on 104 flows), although E10 and E12 show that both controls, and removing
   Attempted flows, do much the same for web attacks, so this is not an effect of the
   defences; botnet becomes more consistent under adversarial training
   (0.85–0.97). Its mean over the 18 runs rises from 0.66 to 0.81–0.82, with at most
   one run worse. E10 tested whether the perturbations are the cause: randomly
   jittered copies of the same attacks reach 0.78, so this gain is not evidence for
   the threat model (see [E10](#e10-augmentation-against-two-controls)).
3. **The same defences do not help XGBoost or the MLP on unseen families.** XGBoost
   loses more runs than it gains (held-out brute force falls to 0.11–0.38 under
   adversarial training, from 0.16–0.57); the MLP gains on DoS and web attacks but
   loses brute force and botnet. Whether a defence helps generalisation depends on
   the model, not only on the defence.
4. **Nothing fixes port scans or later days.** No defence lets XGBoost or the MLP
   detect a single held-out port scan in any run; the random forest's best is 0.76,
   in one seed. On the day-forward split every model and defence stays at or below
   0.19, and the defences mostly lower the trees' recall (random forest 0.137 to
   0.010–0.073). Defences against evasion are not a substitute for training data that
   covers the attacks to come.
5. **A review band does more for unseen families than any training defence, for
   XGBoost.** Sending a further 5% of benign traffic to review raises undefended
   XGBoost's mean held-out recall from 0.56 to 0.83, and its held-out web-attack
   recall to 1.00 in every seed; no training defence raises its mean at all. The
   random forest gets from 0.66 to 0.84, though its coarse scores mean its "5%"
   band flags only about 2.4% of benign test traffic in total. Logistic regression
   and the MLP gain little (0.18 to 0.20, 0.35 to 0.46).
6. **The seed still decides many outcomes**, as in E03: held-out botnet under
   augmentation is 0.94, 0.96 and 0.19 for the random forest and 0.10, 0.69 and 0.06
   for XGBoost. With three seeds, single-run differences should not be read as
   effects; the counts and means above are the more reliable summary.

Caveats specific to this experiment:

- The held-out families differ greatly in size (104 web-attack flows, 230,833 port
  scans), so the 18-run means weight a small family's runs as much as a large one's.
- Defences were designed against evasion; E06 asks only whether they also change
  generalisation. A defence aimed at unseen families (for example, training on
  synthetic novel attacks or anomaly scores) was not tried.

Reproducibility note: the random forest averages its trees' votes in parallel, and the
order of that floating-point sum varies between runs. Repeating E03's random-forest
runs therefore changed ROC-AUC or PR-AUC, from the fourth significant digit onwards,
in 15 of its 18 leave-one-out records, and one threshold in the seventeenth
significant digit, but no alert: every confusion count is identical in all 84 runs.

## RQ4 and RQ5: the defences on every axis

Generated by `robustnids adversarial compare-defences` into
`reports/experiments/defences.md`, from the E05 and E06 records. Recall at a 1%
false-positive rate unless named, mean over seeds; *Unseen* is also a mean over the six
held-out families; training time is on the time-block split, including preparing the
defence.

| Model | Defence | No attack | Attacked | Attacked, 0.1% FPR | Attacked, +5% review | Unseen | Later days | Training (s) | Prediction (ms per 10k) |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | None | 0.965 | 0.491 | 0.216 | 0.805 | 0.176 | 0.002 | 123 | 34 |
| Logistic regression | D3 hardening | 0.827 | 0.827 | 0.253 | 0.968 | 0.099 | 0.055 | 74 | 18 |
| Logistic regression | D2 augmentation | 0.969 | 0.811 | 0.324 | 0.980 | 0.261 | 0.003 | 140 | 34 |
| Logistic regression | D1 adversarial training | 0.973 | 0.956 | 0.324 | 0.984 | 0.251 | 0.002 | 295 | 33 |
| Random forest | None | 1.000 | 1.000 | 0.901 | 1.000 | 0.658 | 0.137 | 150 | 44 |
| Random forest | D3 hardening | 1.000 | 1.000 | 0.997 | 1.000 | 0.483 | 0.010 | 78 | 28 |
| Random forest | D2 augmentation | 1.000 | 1.000 | 0.998 | 1.000 | 0.809 | 0.063 | 159 | 42 |
| Random forest | D1 adversarial training | 1.000 | 1.000 | 0.997 | 1.000 | 0.818 | 0.073 | 334 | 41 |
| XGBoost | None | 1.000 | 1.000 | 0.911 | 1.000 | 0.562 | 0.058 | 76 | 34 |
| XGBoost | D3 hardening | 1.000 | 1.000 | 0.998 | 1.000 | 0.377 | 0.065 | 48 | 26 |
| XGBoost | D2 augmentation | 1.000 | 1.000 | 0.999 | 1.000 | 0.501 | 0.010 | 80 | 33 |
| XGBoost | D1 adversarial training | 1.000 | 1.000 | 0.999 | 1.000 | 0.506 | 0.009 | 178 | 34 |
| MLP | None | 0.998 | 0.968 | 0.805 | 0.993 | 0.350 | 0.000 | 151 | 40 |
| MLP | D3 hardening | 0.987 | 0.987 | 0.981 | 0.996 | 0.403 | 0.000 | 101 | 24 |
| MLP | D2 augmentation | 0.996 | 0.995 | 0.983 | 0.998 | 0.390 | 0.000 | 169 | 40 |
| MLP | D1 adversarial training | 0.989 | 0.989 | 0.983 | 0.992 | 0.386 | 0.000 | 359 | 41 |

The answer to RQ4 and RQ5 in one line per defence:

- **D2, perturbation augmentation, is the best default.** It removes the evasion gap
  for the trees and the MLP and costs 5–14% more training time and nothing at
  prediction. It also raises the random forest's mean recall on unseen families from
  0.66 to 0.81 (adversarial training: 0.82), but randomly jittered copies of the same
  attacks reach 0.78 (E10), so that gain is not attributed to the perturbations.
- **D1, adversarial training, is needed only for the linear model** (0.956 under
  attack against 0.811 with augmentation), at about 2.2–2.4 times the training time;
  for the other models it matches augmentation.
- **D3, feature hardening, gives robustness by construction and the fastest models**
  (a third to a half less training time, 25–45% faster prediction), but loses
  detection of unseen families for the trees and the linear model, and all of
  logistic regression's brute-force detection.
- **D4, a review band,** costs analyst time rather than accuracy, and is the only
  measure that helps XGBoost on unseen families; calibration added nothing.
- **No defence helps on later days.** Temporal shift remains the largest unsolved
  problem in these results.

## E10–E12: controls for the first version of the paper (RQ2, RQ4, RQ5)

Source: `reports/experiments/E10a/`, `E10b/`, `E11/` and `E12/` (commit `44ae7cd`; the
time-block, six leave-one-family-out and day-forward splits; seeds 42, 43 and 44; 384
runs). Decision 0012 fixed the questions and how the answers would be read before any
run: whether augmentation's gain on unseen families comes from its perturbations, how
much detection survives at a 0.01% false-positive rate, and whether Attempted flows
change the results.

### E10: augmentation against two controls

Both controls add exactly the training attacks that augmentation (D2) would perturb,
drawn with the same seed. E10a adds them unchanged; E10b changes each feature by D2's
amount with a random sign, which keeps the size of the change but not its physical
meaning. Recall of the held-out family at a 1% false-positive rate, seeds 42 / 43 / 44,
for the random forest (the undefended column is E11, identical to E03):

| Held-out family | None | Duplicates (E10a) | Jittered copies (E10b) | D2 augmentation |
|---|---|---|---|---|
| DDoS | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| DoS | 0.99 / 1.00 / 0.99 | 0.99 / 1.00 / 0.97 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Brute force | 0.59 / 0.58 / 0.58 | 0.57 / 0.57 / 0.57 | 0.57 / 0.58 / 0.58 | 0.86 / 0.58 / 0.99 |
| Botnet | 0.43 / 0.74 / 0.98 | 0.96 / 0.85 / 0.90 | 0.23 / 0.95 / 0.21 | 0.94 / 0.96 / 0.19 |
| Web attack | 0.25 / 0.55 / 0.44 | 0.88 / 0.95 / 0.43 | 0.88 / 0.94 / 0.26 | 0.87 / 0.99 / 0.97 |
| Port scan | 0.35 / 0.35 / 0.02 | 0.40 / 0.35 / 0.01 | 0.99 / 0.99 / 0.89 | 0.36 / 0.76 / 0.09 |

Across all six held-out families and three seeds (18 runs per model), the number of
runs in which each change raised (+) or lowered (−) recall by at least 0.10 against the
undefended model with the same seed, and the mean recall over the 18 runs:

| Model | None | Duplicates (E10a) | Jittered copies (E10b) | D2 augmentation |
|---|---|---|---|---|
| Logistic regression | 0.18 | +0 / −0, 0.18 | +0 / −1, 0.15 | +3 / −1, 0.26 |
| Random forest | 0.66 | +4 / −0, 0.75 | +6 / −3, 0.78 | +8 / −1, 0.81 |
| XGBoost | 0.56 | +0 / −3, 0.49 | +1 / −3, 0.52 | +2 / −4, 0.50 |
| MLP | 0.35 | +2 / −3, 0.36 | +6 / −1, 0.47 | +4 / −4, 0.39 |

What this shows:

1. **The pre-registered reading: augmentation's gain on unseen families is not
   evidence for the threat model.** Jittered copies raise the random forest's mean
   held-out recall to 0.781, within 0.05 of augmentation's 0.809, so under decision
   0012 the gain is attributed to more attack flows or generic change rather than to
   physically meaningful perturbations. Unchanged duplicates alone give 0.746, more
   than half of the gain. E06's reading that perturbed copies "cover some of the space
   where new families fall" is withdrawn.
2. **One family responds only to augmentation (exploratory, post hoc).** Held-out brute force
   rises to 0.86 and 0.99 under augmentation in two of three seeds and stays at
   0.57–0.59 under both controls, as without a defence.
3. **Random jitter, not augmentation, finds port scans (exploratory).** The random
   forest detects 0.89–0.99 of held-out port scans with jittered copies in every
   seed, against 0.02–0.35 without a defence and 0.09–0.76 with augmentation. XGBoost
   and the MLP stay at or below 0.004 under jitter. Random variation of the known
   attacks evidently widens the region the forest accepts as malicious in a direction
   the physical perturbations do not.
4. **On the day-forward split, jitter helps and augmentation hurts the random forest**:
   0.19–0.35 with jittered copies, 0.11–0.19 without a defence, 0.01–0.12 with
   augmentation. No control changes the picture for the other models.
5. **The controls do not help XGBoost or logistic regression**; jitter helps the MLP
   more than augmentation does (0.47 against 0.39).
6. **Three seeds cannot rank the changes that do help.** E12 below shows that removing
   0.6% of the training rows moves the random forest's mean by 0.11, and single runs by
   up to 0.84. Duplicates, jitter and augmentation (0.75–0.81) are within that range of
   each other. Only the port-scan pattern (every seed) and the brute-force pattern
   (two of three seeds) are larger than it; the breakdown by family is post hoc.

### E11: a 0.01% false-positive rate

E11 reruns E02's time-block and day-forward runs and E03's leave-one-family-out runs
with a third threshold. At 1% and 0.1% it reproduces them: all 1,536 confusion counts
in the 96 runs are identical. The only differences are random-forest ROC-AUC or PR-AUC
from the fourth significant digit onwards in 17 records and one threshold in the
seventeenth significant digit, the summation-order rounding described under E06.

Recall at three false-positive rates, mean over seeds (the held-out column is also a
mean over the six families):

| Model | Time-block 1% / 0.1% / 0.01% | Held-out families 1% / 0.1% / 0.01% | Day-forward 1% / 0.1% / 0.01% |
|---|---|---|---|
| Logistic regression | 0.965 / 0.916 / 0.186 | 0.176 / 0.164 / 0.039 | 0.002 / 0.000 / 0.000 |
| Random forest | 1.000 / 0.997 / 0.967 | 0.658 / 0.316 / 0.160 | 0.137 / 0.053 / 0.000 |
| XGBoost | 1.000 / 0.999 / 0.992 | 0.562 / 0.335 / 0.171 | 0.058 / 0.046 / 0.000 |
| MLP | 0.998 / 0.994 / 0.980 | 0.350 / 0.186 / 0.056 | 0.000 / 0.000 / 0.000 |

What this shows:

1. **On the benchmark split, the nonlinear models keep almost all their detection at
   0.01%** (0.967–0.992), about 32 false alarms in a capture day of roughly 320,000
   benign flows. Logistic regression falls to 0.186.
2. **Unseen families collapse further.** At 0.01% the only held-out family still
   detected is DDoS (random forest 0.876, XGBoost 0.986, MLP 0.331, logistic
   regression 0.227); every other held-out family is at or below 0.072 for every
   model. On the day-forward split every model detects nothing.
3. **The threshold rests on very few benign flows and transfers imperfectly.** Across
   the 96 runs the realised test false-positive rate at the 0.01% threshold has a
   median of 1.16 per 10,000 benign flows, and all but one run lie between 0.04 and
   2.8. The exception is logistic regression on the day-forward split, seed 43, at
   19.3 per 10,000: nineteen times the target, because its validation and test days
   differ.

### E12: Attempted flows excluded

E12 repeats E11 with the 11,979 Attempted flows (an attack tool connected but no
effective payload was seen; decision 0004 counts them as benign) removed from every
partition: 14 to 9,727 flows from training, up to 2,736 from validation and 1,269 to
11,940 from test, depending on the split.

- **Thresholds and false alarms change little.** At 1% the threshold falls in 62 of
  96 runs, rises in 15 and is unchanged in 19; test false positives per 10,000 benign
  flows fall by a median of 5.4, since Attempted flows look like attacks but counted
  as benign. At 0.1% and 0.01% the median change is under 0.4 per 10,000.
- **Time-block and day-forward recall do not change** by more than 0.015 for any
  model.
- **Excluding them lets the random forest detect unseen web attacks.** Its held-out
  web-attack recall rises from 0.25 / 0.55 / 0.44 to 0.94 / 0.96 / 0.96. Thursday
  holds about 1,950 Attempted web-attack flows against 104 effective ones; counted as
  benign training traffic, they teach the forest that web-attack-shaped flows are
  normal. XGBoost (0.12 / 0.43 / 0.77 to 0.08 / 0.15 / 0.76) and the MLP show no
  consistent change.
- **Botnet and port scans move without a consistent direction.** The random forest's
  held-out botnet recall goes from 0.43 / 0.74 / 0.98 to 0.85 / 0.92 / 0.14, despite
  4,067 Attempted botnet flows. Port scans have no Attempted flows, yet its recall
  moves from 0.35 / 0.35 / 0.02 to 0.36 / 0.56 / 0.35; XGBoost and the MLP stay below
  0.01.
- **Mean held-out recall:** random forest 0.658 to 0.765, MLP 0.350 to 0.389, logistic
  regression 0.176 to 0.180, XGBoost 0.562 to 0.545.

Decision 0004 stays the default, so E01–E12 remain comparable. The labelling of
Attempted flows is a choice that decides whether one model detects one unseen family,
and it is reported as such.

Caveats specific to these experiments:

- The controls were compared with augmentation's existing runs (E06c), not rerun with
  it; the shared seed fixes the same flows, and E11 confirms that the undefended runs
  reproduce exactly.
- Jittered flows are not valid attacks; they test only whether the size of a change,
  rather than its meaning, matters.
- At 0.01% each threshold rests on a few dozen benign validation flows or fewer
  (about 23 in seed 42's time-block split, 14 in its day-forward split), so recall at
  that rate is a coarse estimate; the realised rate is reported with every run.

## E07: evaluation protocols on UNSW-NB15 (RQ1)

Source: `reports/experiments/E07a/` and `E07b/` (commit `d4bd17a`; seeds 42, 43 and 44;
72 runs). The same four models as on CIC-IDS2017, on the random, duplicate-grouped and
time-block splits of UNSW-NB15
([decision 0009](decisions/0009-unsw-nb15-labels-features-and-splits.md)), each with all
36 behavioural features (E07a) and without the three TTL features (E07b). In the random
split, 81% of test attacks have an exact copy in training; in the duplicate-grouped
split, none; in the time-block split, 27%.

Recall at a 1% false-positive rate, mean over seeds (range):

| Split | Features | Logistic regression | Random forest | XGBoost | MLP |
|---|---|---|---|---|---|
| Random | with TTL | 0.986 | 0.997 | 0.997 | 0.993 |
| Random | without TTL | 0.286 | 0.996 | 0.996 | 0.991 |
| Duplicate-grouped | with TTL | 0.986 (0.984–0.987) | 0.995 | 0.995 | 0.993 |
| Duplicate-grouped | without TTL | 0.287 (0.278–0.296) | 0.995 | 0.994 | 0.991 |
| Time-block | with TTL | 0.983 (0.979–0.988) | 0.988 (0.983–0.993) | 0.988 (0.983–0.991) | 0.987 (0.981–0.990) |
| Time-block | without TTL | 0.306 (0.269–0.375) | 0.987 (0.982–0.992) | 0.986 (0.982–0.990) | 0.985 (0.980–0.989) |

What this shows:

1. **As on CIC-IDS2017, the protocol barely moves the headline numbers.** Going from a
   random to a time-block split lowers the trees' recall by about 0.01, and removing
   exact copies from the test set changes almost nothing. The random split still flatters
   slightly: on its test attacks that have no copy in training, the trees reach 0.984
   rather than 0.997, and logistic regression 0.936 rather than 0.986.
2. **The TTL shortcut matters only to the linear model.** Without `sttl`, `dttl` and
   `ct_state_ttl`, logistic regression falls from 0.986 to 0.286 at the 1% rate (and from
   0.887 to 0.019 at 0.1%), while the trees and the MLP lose at most 0.002. The
   non-linear models find other features that separate the attacks almost as well, so
   UNSW-NB15's apparent ease is not explained by TTL alone; whether those other features
   are also artefacts of how the attacks were generated, this experiment cannot say.
3. **False alarms concentrate in the second run.** In the random split, the threshold
   that flags 1% of benign validation traffic flags 0.3% of normal traffic from the
   January run and 1.7% from the February run, for every model.

## E08: unseen families and a later run on UNSW-NB15 (RQ2)

Source: `reports/experiments/E08a/` and `E08b/` (commit `d4bd17a`; 216 runs). Each of the
eight families with at least 1,000 records held out in turn, as in E03, and the
period-forward split: train and validate on the January run, test on all of the
February run.

Recall of the held-out family at a 1% false-positive rate, seeds 42 / 43 / 44, with the
TTL features → without them:

| Held-out family | Logistic regression | Random forest | XGBoost | MLP |
|---|---|---|---|---|
| Generic | 0.42/0.57/0.44 → 0.02/0.02/0.02 | 0.52/0.66/0.61 → 0.06/0.06/0.07 | 0.55/0.27/0.42 → 0.08/0.07/0.13 | 1.00/0.99/1.00 → 0.09/0.05/0.79 |
| Exploits | 0.91/0.93/0.92 → 0.64/0.76/0.73 | 0.99/0.99/0.99 → 0.98/0.98/0.98 | 0.98/0.99/0.98 → 0.96/0.96/0.96 | 0.98/0.97/0.99 → 0.95/0.98/0.97 |
| Fuzzers | 0.75/0.78/0.81 → 0.54/0.67/0.65 | 0.78/0.81/0.83 → 0.72/0.76/0.74 | 0.75/0.80/0.81 → 0.69/0.74/0.75 | 0.77/0.79/0.83 → 0.73/0.73/0.78 |
| DoS | 0.98/0.99/0.98 → 0.87/0.92/0.91 | 1.00/1.00/1.00 → 0.99/1.00/0.99 | 1.00/1.00/1.00 → 0.99/0.99/0.99 | 1.00/1.00/1.00 → 0.99/0.99/0.99 |
| Reconnaissance | 0.99/0.99/0.99 → 0.89/0.96/0.94 | 0.99/1.00/0.99 → 0.99/1.00/0.99 | 0.99/1.00/1.00 → 0.99/1.00/0.98 | 0.96/0.99/0.99 → 0.97/0.99/0.98 |
| Analysis | 0.89/0.92/0.92 → 0.95/0.99/0.98 | 0.81/0.83/0.82 → 0.81/0.83/0.82 | 0.80/0.82/0.81 → 0.80/0.82/0.81 | 0.82/0.84/0.84 → 0.83/0.84/0.82 |
| Backdoors | 0.98/0.98/0.98 → 0.92/0.97/0.96 | 1.00/1.00/1.00 → 1.00/1.00/1.00 | 1.00/1.00/1.00 → 1.00/1.00/1.00 | 1.00/1.00/1.00 → 1.00/1.00/0.99 |
| Shellcode | 0.96/0.98/0.98 → 0.68/0.88/0.82 | 0.98/1.00/0.99 → 0.95/0.98/0.97 | 0.98/0.99/0.99 → 0.94/0.98/0.97 | 0.99/1.00/1.00 → 0.98/0.99/0.99 |

The false-positive rate on each held-out test set stays between 0.8% and 1.3% at this
threshold, so these recalls are comparable.

Period-forward, mean over seeds (range): recall and the realised false-positive rate at
the thresholds chosen on January traffic, and ROC-AUC:

| Model | Features | Recall at "1%" | Realised FPR | Recall at "0.1%" | Realised FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | with TTL | 1.000 | 0.209 (0.197–0.218) | 0.973 (0.959–0.989) | 0.016 (0.011–0.021) | 0.998 |
| Random forest | with TTL | 1.000 | 0.214 (0.213–0.216) | 0.385 (0.182–0.649) | 0.008 (0.004–0.013) | 0.989 (0.986–0.991) |
| XGBoost | with TTL | 1.000 | 0.061 (0.046–0.077) | 0.881 (0.757–0.984) | 0.011 (0.007–0.017) | 0.997 (0.996–0.998) |
| MLP | with TTL | 1.000 | 0.030 (0.029–0.032) | 0.957 (0.944–0.979) | 0.012 (0.008–0.016) | 0.998 (0.998–0.999) |
| Logistic regression | without TTL | 0.982 (0.965–0.995) | 0.187 (0.169–0.212) | 0.193 (0.183–0.205) | 0.016 (0.016–0.017) | 0.937 (0.935–0.939) |
| Random forest | without TTL | 1.000 | 0.213 | 0.325 (0.169–0.510) | 0.007 (0.003–0.014) | 0.989 (0.988–0.991) |
| XGBoost | without TTL | 1.000 | 0.045 (0.035–0.057) | 0.910 (0.846–0.975) | 0.010 (0.006–0.017) | 0.997 (0.996–0.998) |
| MLP | without TTL | 0.998 (0.996–0.999) | 0.145 (0.079–0.217) | 0.899 (0.867–0.953) | 0.065 (0.015–0.162) | 0.984 (0.966–0.994) |

What this shows:

1. **Unseen families are mostly detected, except the largest.** With the TTL features,
   the trees and the MLP catch at least 0.96 of held-out Exploits, DoS,
   Reconnaissance, Backdoors and Shellcode, 0.75–0.84 of Fuzzers and Analysis, but only
   0.27–0.66 of Generic for the trees (the MLP: 0.99–1.00). Mean recall over the 24
   held-out runs is 0.87 to 0.95 depending on the model.
2. **Detecting unseen Generic attacks rests on TTL.** Without the three TTL features,
   held-out Generic recall falls to 0.02–0.13 for every model in every seed except one
   MLP run (0.79). Generic is two thirds of the dataset's attacks; the TTL values that
   reveal it come from the attacking hosts, not from what the attack does. For the
   other families, removing TTL costs the trees and the MLP at most 0.09.
3. **Thresholds do not survive the move to the second run.** Every model still detects
   essentially every February attack, and ROC-AUC stays at 0.98–1.00 (0.94 for logistic
   regression without TTL): the ranking of flows holds. But the threshold set on
   January's normal traffic flags 3% to 21% of February's normal traffic on average
   instead of 1%, and the strict "0.1%" threshold 0.7% to 1.6% (6.5% for the MLP without
   TTL). An operator would see 3 to 21 times the expected false alarms.

## UNSW-NB15 against CIC-IDS2017

| Question | CIC-IDS2017 | UNSW-NB15 |
|---|---|---|
| Does a leakage-controlled split change the headline? (RQ1) | Barely: trees 1.000 in random, duplicate-grouped and time-block splits (E02) | Barely: trees 0.997 to 0.988 (E07) |
| Mean recall on held-out families, random forest / XGBoost / MLP / logistic regression (RQ2) | 0.66 / 0.56 / 0.35 / 0.18 (E03) | 0.90 / 0.87 / 0.95 / 0.88 with TTL; 0.82 / 0.82 / 0.85 / 0.74 without (E08) |
| Hardest held-out family | Port scans: under 0.01 for three of four models (E03) | Generic: 0.27–0.66 for the trees, 0.02–0.13 without TTL |
| Training on earlier traffic, testing on later | Recall collapses to at most 0.19: the later days hold families never seen (E02) | Recall stays at 1.00, but false alarms rise 3 to 21 times: the same families recur, the normal traffic changes (E08) |
| Evasion by slowing and padding (RQ3) | Logistic regression and the MLP evaded, trees not (E04) | Not replicated: the files lack what exact recomputation needs (decision 0009) |

Read together: the conclusion that leakage-controlled splits change little while the
attack families overlap holds on both datasets. Generalisation to unseen families is
much better on UNSW-NB15, but its hardest case depends on a dataset artefact, so it is
not evidence that the models learned what Generic attacks do. Time breaks both
detectors in different ways: on CIC-IDS2017 by bringing new attacks, on UNSW-NB15 by
changing the normal traffic, which a fixed threshold does not absorb.

Caveats specific to E07 and E08:

- Five features are excluded on both datasets' terms (decision 0009): the TCP sequence
  numbers and three features whose blanks reveal the capture run. Results with them
  would not be comparable.
- The four attacking hosts send both attacks and about 40,000 normal records; models never see
  addresses, but any feature tied to those hosts can act as an identifier. TTL is the
  one measured here.
- Worms (174 records) is never held out; its per-family recall in E07 rests on 26 test
  records per seed.
- The period-forward split has one later run, recorded with ten times the attack rate;
  it is one shift, not a trend.

## Reproduction from a clean clone

A fresh clone of the code, given only the raw downloads, rebuilt both datasets with
byte-identical audit and split reports and reran seed 42 of E01–E04, E05c, E06c, E07a
and E08a (129 runs). In every run, all confusion counts, thresholds, attack grids and
the rates computed from them equal the committed records'. Three random-forest
records differ in PR-AUC by at most 6.6e-6, the summation-order rounding described
under E06, against a planned tolerance of 1e-6
([REPRODUCIBILITY.md](REPRODUCIBILITY.md), section 7;
[report](../reports/reproduction/report.md)).

## Limitations of E01–E12

- Two datasets, both generated in testbeds in 2015 and 2017; neither is recent
  production traffic.
- The attack and the defences were evaluated on CIC-IDS2017's time-block split only;
  the interaction of evasion with unseen families was not run, and evasion was not
  replicated on UNSW-NB15.
- Default hyperparameters, never tuned for any split (decisions 0006 and 0008).
- Three seeds, each changing both the split and the model, so their effects cannot
  be separated. E12 shows that held-out recall for the small families moves by up to
  0.84 in a single run when 0.6% of the training rows change, so differences of less
  than about 0.1 in mean held-out recall cannot be ranked.
- One attack, the grid search within the threat model; robustness to other
  perturbations is not claimed.
