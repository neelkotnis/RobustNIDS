# 0003: Primary version of CIC-IDS2017

**Status:** Proposed

## Context

The original CIC-IDS2017 CSVs published by the University of New Brunswick contain
documented errors. Engelen et al. (2021) reconstructed or relabelled more than 20% of
the original traffic traces. Liu et al. (2022) released a fully recreated dataset with
reverse-engineered, corrected and published labelling logic. Lanvin et al. (2023)
report further errors, including duplicated traffic captures.

This project's grouped and temporal splits need flow identifiers (source and
destination IP, ports, protocol) and timestamps. The UNB "MachineLearningCSV" bundle is
believed to omit these columns; the "GeneratedLabelledFlows" bundle includes them.
Both points must be checked against the actual files.

## Proposed decision

Use the corrected release of Liu et al. (2022) as the primary dataset, provided that:

1. it can be downloaded from its official source under terms that permit academic use;
2. it includes flow identifiers and timestamps.

Flows labelled "Attempted" follow the dataset authors' recommended treatment, recorded
in the data audit. The original UNB release is cited, and may be audited for comparison
if time allows.

## Alternatives

- **Original UNB release (GeneratedLabelledFlows):** maximises comparability with older
  papers, but builds every result on known labelling errors.
- **Both versions throughout:** doubles the experimental cost for limited research
  benefit.

## Consequences

Results are less directly comparable with older papers that used the original release,
but comparable with recent work on corrected data, including the closest prior work.
The dataset documentation and data audit (Milestone 2) depend on this decision.
