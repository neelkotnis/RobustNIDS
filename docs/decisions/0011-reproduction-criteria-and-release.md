# 0011: Reproduction criteria and the first release

**Status:** Accepted (19 December 2026)

## Context

Each run record names the commit, data hash and configuration that produced it, and
several experiments were already checked against earlier ones: E05a against E04, E06a
against E03, and the served model against E05c. What had not been shown is that the
released code, cloned fresh, rebuilds the data and reproduces the results without
anything left over from development. The 16 experiments took about 31 hours of
training and attack time on the development laptop, so repeating all of them was not
practical.

The roadmap's original criterion was agreement "within confidence intervals". The
checks so far reproduced confusion counts exactly, so a weaker criterion would hide
differences the pipeline is able to avoid.

## Decision

1. **Rerun a cross-section:** seed 42 of E01, E02, E03, E04, E05c, E06c, E07a and E08a
   (129 runs, about 3.7 hours of training), covering every research question and both
   datasets ([REPRODUCIBILITY.md](../REPRODUCIBILITY.md), section 1).
2. **Start from a fresh clone** with only the raw downloads, verified by hash; the data
   audit and split reports it regenerates must be byte-identical to the committed ones.
3. **Hold the rerun to exact agreement:** counts, attack grids and every rate computed
   from them must be equal; thresholds may differ by 1e-12 and ranking metrics,
   Brier scores and training losses by 1e-6, the size of the random forest's
   summation-order rounding. Timings and environments are not compared.
4. **Tooling:** `--seeds` on `experiment run` and `adversarial attack`, and
   `experiment compare`, which writes the committed `reports/reproduction/report.md`
   listing every difference.
5. **Release 1.0.0** with the served model rebuilt from the released commit and
   attached with its card and checksums, rather than committed.

## Consequences

- The report shows reproduction of one seed of eight experiments on one machine, not
  of every number on every platform; it says so.
- A difference anywhere is reported run by run rather than averaged away, so a failed
  reproduction is visible and can be investigated before the release.
- Anyone with the raw data can repeat the check with the same commands, and anyone
  without it can check the released model with `robustnids model check`.
