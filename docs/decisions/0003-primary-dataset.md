# 0003: Primary version of CIC-IDS2017

**Status:** Accepted (6 December 2026)

## Context

The original CIC-IDS2017 CSVs published by the University of New Brunswick contain
documented errors. Engelen et al. (2021) reconstructed or relabelled more than 20% of
the original traffic traces. Liu et al. (2022) released a fully recreated dataset with
reverse-engineered, corrected and published labelling logic. Lanvin et al. (2023)
report further errors, including duplicated traffic captures.

This project's grouped and temporal splits need flow identifiers (source and
destination IP, ports, protocol) and timestamps.

## Decision

Use the corrected release of Liu et al. (2022), downloaded from the authors' CNS2022
dataset page (`CICIDS2017_improved.zip`), as the primary dataset. The original UNB
release is cited as the source of the underlying traffic.

Verified on the downloaded file:

- Size 343,549,013 bytes; SHA-256 recorded in `data/manifests/cicids2017_improved.json`.
- Five daily CSV files (`monday.csv` to `friday.csv`) with an identical 91-column
  header, including `Flow ID`, source and destination IP and port, `Protocol`,
  `Timestamp`, `Label` and `Attempted Category`.

The treatment of flows with an Attempted label is decided in Milestone 3, after the
data audit has measured how many there are and in which categories.

## Alternatives

- **Original UNB release:** maximises comparability with older papers, but builds every
  result on known labelling errors.
- **Both versions throughout:** doubles the experimental cost for limited research
  benefit.

## Consequences

Results are less directly comparable with older papers that used the original release,
but comparable with recent work on corrected data, including the closest prior work.
