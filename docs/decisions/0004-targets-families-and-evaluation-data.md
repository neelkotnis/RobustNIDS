# 0004: Targets, attack families and evaluation data

**Status:** Accepted (6 December 2026)

## Context

The data audit (`docs/DATA_AUDIT_FINDINGS.md`) measured 11,979 Attempted flows, 18.3%
repeated feature vectors, label conflicts concentrated in two port-scan labels, and
near-total host-pair overlap between training and test attack traffic under random
splitting.

## Decision

1. **Attempted flows are benign** for the binary task. Their original label and the
   family of the attack that produced them (`source_family`) are kept, so a sensitivity
   check can exclude them instead.
2. **Attack families:** brute force, DoS, DDoS, port scan (`Portscan` and
   `Infiltration - Portscan`), botnet, web attack, infiltration and Heartbleed.
   Infiltration (36 flows) and Heartbleed (11) are too small to evaluate as held-out
   families and are reported descriptively only. Implemented in
   `robustnids.data.labels`.
3. **Duplicates and label conflicts stay in the data.** Every evaluation also reports
   results on test flows whose feature vector never occurs in training.
4. **Split regimes:** stratified random (diagnostic baseline only), duplicate-grouped,
   time-block, day-forward and leave-one-family-out. Conversation grouping is not used
   as a split regime because it cannot separate attack traffic.

## Alternatives

- **Exclude Attempted flows:** removes realistic benign-looking tool traffic from the
  benign class; kept as a sensitivity check.
- **Remove duplicates and conflicting vectors** (as in Zaro, arXiv:2611.00713): simpler,
  but hides how much reported performance depends on memorisation, which this project
  sets out to measure.

## Consequences

Binary prevalence and family counts used throughout the project follow from these
choices and are pinned by the real-data regression tests in `tests/test_real_data.py`.
