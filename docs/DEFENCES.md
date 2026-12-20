# Defences and their evaluation (Milestone 7, RQ4 and RQ5)

**Status:** Accepted (8 December 2026), with the decisions in section 9.

RQ4 asks which defences improve robustness and whether they also help on unseen attack
families. RQ5 asks what they cost. The headline hypothesis, to test rather than assume:
**a defence that improves robustness to the E04 attacks does not necessarily improve
detection of attack families never seen in training.**

## 1. What E04 leaves to defend

Under the threat model in `THREAT_MODEL.md`, the tree ensembles were not evaded at a
1% false-positive rate; logistic regression fell from 0.965 to 0.491 robust recall,
mainly to padding, and the MLP lost botnet and, depending on the seed, brute force. At
the stricter 0.1% rate, a 10× slowdown cut every model's port-scan detection. Defences
therefore matter most for logistic regression and the MLP, but every defence is run on
all four models: a defence that costs the trees clean or unseen-family performance is a
finding too.

## 2. The defences

### D1. Adversarial training (worst-case augmentation)

1. Train the model as in E02.
2. Attack every malicious flow in the **training** partition with the E04 grid search,
   and keep, for each flow, the allowed perturbation with the lowest score (the one
   the attacker would choose).
3. Add those perturbed flows to the training data, labelled as attacks, and retrain
   from scratch with the same configuration and seed.

One round, as in the standard formulation of adversarial training as training on the
worst case within the threat model. Validation and test data are never perturbed for
training, and thresholds are still chosen on validation benign flows, so the
false-positive rate stays controlled. Every perturbed training flow passes the
constraint validator.

To keep the cost bounded, the attack in step 2 runs on at most 20,000 malicious
training flows per family, sampled with the run's seed.

### D2. Perturbation augmentation (the cheap variant)

As D1, but each malicious training flow gets one perturbation drawn uniformly from the
settings it is allowed, without querying the model. This separates the effect of
seeing slowed and padded attacks at all from the effect of seeing the worst ones, and
costs no attack queries.

### D3. Feature hardening

Train on the **invariant** features only: the 45 of the 81 flow features that no
allowed perturbation changes, such as packet counts, flags, header lengths, initial
window sizes and backward packet sizes. They are the `invariant` feature set, derived in
code from the features the perturbations recompute, and a property-based test checks
that no allowed perturbation changes any of them. By construction no allowed perturbation can change these features, so
robust recall equals clean recall; the questions are what this costs in clean
detection, and whether it helps or hurts on unseen families. It also tests an
explanation of E04: if the trees lose little when restricted to invariant features,
their robustness came from relying on them.

### D4. Calibration with abstention

Calibrate each model's scores on the validation partition (isotonic regression), then
add a second, lower threshold: flows between the two thresholds are not alerted but
sent to review. The band is set on validation benign flows to send a fixed extra share
of benign traffic to review (1% and 5%). Reported: how many evading and unseen-family
flows land in review rather than being missed, against the extra benign review load.
Calibration also reports the Brier score before and after.

D4 needs no retraining, so it is applied to the baseline model and to each defended
model.

## 3. Evaluation: every defence on every axis

| Axis | Split | Measured |
|---|---|---|
| Clean | time-block | recall and false positives at 1% and 0.1% FPR, as E02 |
| Adversarial | time-block | robust recall under the E04 grid, re-run against the **defended** model (adaptive: the attacker queries the model it is attacking) |
| Unseen families | leave-one-family-out, six splits | recall on the held-out family, as E03; for D1 and D2 the augmentation uses only the families in training |
| Temporal | day-forward | recall on Wednesday to Friday, as E02 |
| Cost | all | training time, inference time per 10,000 flows, extra benign review load (D4) |

The baselines are the committed E02, E03 and E04 records: same splits, seeds, models
and thresholds procedure, so each defence is compared on identical test flows.

**Statistics.** Three seeds (42, 43, 44) as before, reporting mean and range. Because
every defence is evaluated on the same test flows as its baseline, results are also
reported as paired per-seed differences, which remove the split's own variance.

## 4. Experiments and compute

| Experiment | Defences | Splits | Runs |
|---|---|---|---|
| E05 | D1, D2, D3 (+ D4 on each) | time-block, with the E04 re-attack | 3 defences × 4 models × 3 seeds = 36 |
| E06 | D1, D2, D3 (+ D4 on each) | six leave-one-family-out splits and day-forward | 3 × 4 × 3 × 7 = 252 |

Estimated from the E02 and E04 timings: E05 takes about three hours (D1 trains twice
and attacks the training set). E06 takes about 14 hours: roughly 8 for D1, 3.5 for D2
and 3 for D3. Runs are resumable, so E06 can be spread over two nights; alternatively
it can be reduced (decision 4).

## 5. What would count as an answer

- **RQ4, robustness:** a defence helps if robust recall under the full budget rises
  with no more than a small loss in clean recall, consistently across seeds.
- **RQ4, unseen families:** whether the same defence raises, leaves unchanged or
  lowers held-out-family recall. The headline hypothesis is supported if some defence
  improves robustness without improving, or while harming, unseen-family detection.
- **RQ5:** one table per model with clean, adversarial, unseen-family and temporal
  recall alongside the costs, so the trade-offs are visible together.

## 6. Implementation notes

How the design above is carried out in code (`src/robustnids/adversarial/defences.py`):

- **Same flows for D1 and D2.** The 20,000-per-family cap applies to both defences,
  with the same sample for a given seed, so D1 and D2 differ only in how each flow's
  perturbation is chosen. Flows that no grid pair may perturb are skipped and counted.
- **D1 choice.** For each sampled flow, the allowed non-identity pair that the base
  model scores lowest; ties go to the cheaper pair. One consequence to keep in mind
  when reading the results: for a model whose score moves monotonically with the
  perturbed features, such as logistic regression, the worst case is usually the
  largest budget, so D1 adds flows at the corner of the grid only.
- **Weights.** Training still balances benign and attack flows; the added flows share
  the attack half of the weight with the original attacks.
- **D4 without a second model.** Isotonic calibration is monotone, so thresholds on
  calibrated and raw scores flag the same flows. The review bands are therefore the
  frozen thresholds at FPR 0.02 and 0.06 (alert at 0.01, plus 1% or 5% of benign
  traffic to review), and calibration is reported as the test Brier score before and
  after. Robust recall at a review threshold counts flows that are alerted or sent to
  review when the attacker minimises the score, so an attacker who knows about the
  review band is assumed.
- **Records.** Every run records what its defence did: flows sampled per family,
  flows added, flows out of reach, validator rejections and the chosen pairs, with the
  time spent preparing them. D1 records also hold the base model's test recall, which
  must match the baseline run with the same seed.
- **Configurations.** E05a–d and E06a–d are the baseline (needed for D4 and the paired
  differences), D3 (`feature_set = "invariant"`), D2 and D1. E06a adds the baseline
  with review thresholds on the E06 splits, a few hours beyond the estimate in
  section 4.

## 7. Controls for augmentation (decision 0012)

Augmentation adds about 65,000 training attacks, so an effect it has could come from
the extra flows rather than from the perturbations. Two controls add the same flows,
chosen by the same draw, in the same number:

- **Duplication** (E10a) adds them unchanged.
- **Jitter** (E10b) adds each with the same feature changes as its augmented copy,
  each with a random sign: as much change, in no physically meaningful direction.

If a control matches augmentation, augmentation's effect is not evidence for the threat
model's perturbations.

Result: on unseen families, jittered copies raise the random forest's mean recall to
0.78 against augmentation's 0.81, so that gain is not attributed to the perturbations.
Augmentation's effect on evasion, the purpose it was designed for, is unaffected
([RESULTS.md, E10](RESULTS.md#e10-augmentation-against-two-controls)).

## 8. Out of scope

- Defences against attackers outside the threat model (adding packets, changing flags).
- Certified robustness, and adversarial training with several rounds.
- Tuning hyperparameters for the defended models; they keep the baseline
  configurations so that differences come from the defence.

## 9. Decisions at review

1. All four defences are run; D2 makes D1's result interpretable at little cost.
2. D1's training-set attack is capped at 20,000 flows per family.
3. Abstention bands send 1% and 5% extra benign traffic to review.
4. E06 runs in full, over two nights if needed, using `--resume`.
