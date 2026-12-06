# 0008: Design of the evaluation-protocol experiments (Milestone 5)

**Status:** Accepted (6 December 2026). Supersedes item 4 of decision 0006.

## Decisions

1. **Three seeds (42, 43, 44), each selecting both the split and the model's
   randomness.** Splits are saved per seed in `data/splits/<dataset>/seed<k>/` with a
   summary in `reports/splits/<dataset>/seed<k>.md`. Varying only model seeds would
   understate uncertainty, because how flows fall into partitions usually moves results
   more than model initialisation does. Results are reported as mean ± standard
   deviation across seeds.
2. **One fixed configuration per model across all splits; no hyperparameter search in
   Milestone 5.** E02 asks how much the evaluation protocol alone changes reported
   performance. Tuning separately for each split would mix protocol effects with tuning
   effects. This replaces the plan in decision 0006 to tune on validation data in this
   milestone.
3. **Four models:** scikit-learn logistic regression, random forest, XGBoost and the
   MLP. The NumPy logistic regression has served its purpose (it reaches the same
   optimum as scikit-learn's, decision 0007) and is not repeated, which keeps the
   overnight run near four hours on the development laptop.
4. **Uncertainty for small families comes from 95% Wilson intervals** on per-family
   recall, stored in every run record. Some held-out families are small (104 web-attack
   and 736 botnet flows), where a point estimate alone would overstate certainty. Block
   bootstrapping, mentioned in the original plan, is not used: it would require
   storing every test score, and seed variation plus Wilson intervals already cover
   the two sources of uncertainty that matter here.
5. **Benign drift is reported per test day** on the day-forward split: the
   false-positive rate at the frozen validation threshold, separately for Wednesday,
   Thursday and Friday.

## Experiments

| ID | Question | Splits |
|---|---|---|
| E02 | How much does the evaluation protocol change reported performance? (RQ1) | random, duplicate-grouped, time-block, day-forward |
| E03 | Can models detect an attack family never seen in training? (RQ2) | leave-one-family-out for each of the six evaluated families |

## Consequences

E01 (one seed, five models) remains the baseline comparison of models. Long runs can
be interrupted and continued with `--resume`, which reuses only records produced by the
same clean commit.
