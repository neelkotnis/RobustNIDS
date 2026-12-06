# Results so far

Interpretation of generated results. Every figure is copied from a generated summary
under `reports/`; regenerate rather than edit.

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
