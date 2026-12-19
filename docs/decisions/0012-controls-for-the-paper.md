# 0012: Controls before the first version of the paper

**Status:** Accepted (20 December 2026)

## Context

A review of the paper draft found three results that the existing experiments cannot
support as stated:

1. **Perturbation augmentation (D2)** raises the random forest's mean recall on
   held-out families from 0.66 to 0.81 (E06c). D2 adds about 65,000 training attacks,
   so the gain could come from the extra attack flows or from generic regularisation
   rather than from the perturbations.
2. **The operating point.** Recall is reported at 1% and 0.1% false-positive rates. On
   millions of flows a day, 1% is unusable; the validation data is large enough to set
   a 0.01% threshold.
3. **Attempted flows** (an attack tool connected but delivered no effective payload)
   count as benign (decision 0004). They are attack-tool traffic, so they may shape the
   model and raise the thresholds, especially for port scans.

Each can be answered with the existing pipeline in a few hours of computation.

## Decision

Four experiments, all on the time-block, leave-one-family-out and day-forward splits
of CIC-IDS2017, with the four models and seeds 42, 43 and 44 (96 runs each):

| ID | What changes | Question |
|---|---|---|
| E10a | `defence = "duplication"`: the training attacks D2 would perturb, added unchanged | Is D2's gain due to more attack flows? |
| E10b | `defence = "jitter"`: the same flows, each feature changed by D2's amount with a random sign | Is D2's gain due to any change of that size, rather than to physically meaningful perturbations? |
| E11 | `target_fprs` adds 0.0001 | How much detection survives at a 0.01% false-positive rate? |
| E12 | `attempted = "excluded"`: Attempted flows leave every partition | Do Attempted flows change thresholds or detection? |

Both controls draw exactly the choices D2 draws for the same seed, so they use the same
flows in the same number as E05c and E06c; only what is added differs. Jittered flows
are not valid attacks and are not checked by the constraint validator. E10a and E10b
also add the 0.0001 threshold.

**How the results will be read, fixed before running:**

- If either control raises the random forest's mean held-out recall (over the six
  families and three seeds) to within 0.05 of D2's 0.809, D2's gain is attributed to
  more attack flows or generic change, not to the threat model's perturbations. If both
  stay within 0.05 of the undefended 0.658, the perturbations are what helps. Anything
  in between is reported as partial. The paper reports the result either way.
- E11's 1% and 0.1% results must reproduce E02 and E03 exactly; any difference is a
  reproduction failure to be explained first. At 0.0001 the validation thresholds rest
  on a few dozen benign flows or fewer (about 23 in seed 42's time-block split and 14
  in its day-forward split), so the
  realised test false-positive rate is reported next to every recall.
- E12 is compared with E11 run by run: thresholds, realised false-positive rates and
  per-family recall, with port scans and botnet discussed explicitly.

**Order:** E10a, E10b, E11, E12, so that the result that matters most for the paper
finishes first.

## Consequences

- `ExperimentConfig` gains an `attempted` key (`"benign"` by default) and two defence
  values, `"duplication"` and `"jitter"`. Every new run record names its Attempted
  treatment; `experiment compare` accepts records that predate the key when the rerun
  says `"benign"`.
- Nothing in E01–E08 changes. The paper's first version reports D2's effect on unseen
  families as preliminary unless E10 has finished, and states the result of E10 once it
  has.
- Further statistics (a block bootstrap over time blocks, separating split seeds from
  model seeds) and an unseen-tool split are left for the paper's second version.
