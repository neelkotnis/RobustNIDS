# 0005: Five-minute capture blocks for the time-block split

**Status:** Accepted (6 December 2026)

## Context

The time-block split keeps contiguous blocks of capture time in one partition, and the
leave-one-family-out splits reuse its benign test traffic. Blocks cannot be divided,
and some campaigns are extremely dense: DoS Hulk produced about 158,000 flows in under
twenty minutes. With ten-minute blocks, one or two blocks hold most of a family, and
whichever partition receives them receives the family.

The choice was made **before any model was trained**, from partition composition alone
(seed 42), so it cannot have been tuned towards favourable results. Figures from
`robustnids splits make --block-minutes N`:

| Time-block test set | 10 min | 5 min | 2 min |
|---|---|---|---|
| DoS flows in test | 225 | 15,973 | 26,682 |
| DDoS flows in test | 15,846 | 24,536 | 9,733 |
| Attack share of test (dataset: 24.1%) | 11.6% | 21.2% | 21.6% |
| Test attacks with an exact copy in training | 47.8% | 37.6% | 41.9% |
| Validation attacks with an exact copy in training | 18.2% | 36.0% | 57.8% |
| Train / validation / test share of flows | 69 / 18 / 14% | 67 / 17 / 15% | 69 / 16 / 15% |

## Decision

Use five-minute blocks (`DEFAULT_BLOCK_MINUTES = 5`).

- Ten-minute blocks leave DoS almost absent from test (225 flows), making time-block
  DoS results meaningless.
- Two-minute blocks give 57.8% of validation attacks an exact copy in training, so model
  selection would reward memorisation.
- Five-minute blocks give every large family a substantial test share, a test attack
  share close to the dataset's, and the lowest exact-copy share of the three.

## Consequences

Botnet and web attack still reach test with few flows (25 and 18) at any block size,
because their campaigns are small. Their primary evaluation is leave-one-family-out,
where all of their flows are tested. Sensitivity to the split seed is measured in
Milestone 5 by repeating experiments over several seeds.
