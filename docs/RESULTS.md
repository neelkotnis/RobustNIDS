# Results so far

Interpretation of generated results. Every figure comes from a generated summary or
run record under `reports/`; regenerate rather than edit.

Contents: [E01](#e01-baseline-detection-on-the-time-block-split) baseline models ·
[E02](#e02-the-same-models-under-four-evaluation-protocols-rq1) evaluation protocols ·
[E03](#e03-attack-families-never-seen-in-training-rq2) unseen attack families ·
[E04](#e04-constrained-evasion-by-slowing-and-padding-rq3) constrained evasion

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
   attack families and to later days is measured in Milestone 5.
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

## Limitations of E01–E04

- One dataset; Milestone 8 repeats the experiments on UNSW-NB15.
- E04 attacks the time-block split only; the interaction of evasion with unseen
  families is part of Milestone 7.
- Default hyperparameters, never tuned for any split (decisions 0006 and 0008).
- Three seeds, each changing both the split and the model, so their effects cannot
  be separated.
- The behavioural feature set only.
