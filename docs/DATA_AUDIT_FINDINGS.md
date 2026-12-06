# Data audit findings: corrected CIC-IDS2017

This document interprets the generated audit in
`reports/data_audit/cicids2017_improved/report.md` (source SHA-256 `97fdb91d…c48883`).
Every figure below is taken from that report or its tables; recompute them with
`robustnids data audit` rather than editing them here.

## 1. Integrity

- 2,099,976 flows across five daily files; the per-day counts sum to the total.
- Five flows have infinite `flow_bytes_per_s` and `flow_packets_per_s` because their
  duration is zero. Excluding them leaves 2,099,971 flows, and 1,715,213 distinct
  flow-feature vectors remain. Both figures agree with independent work on the same
  release (Zaro, arXiv:2611.00713, reports 2,099,971 and 1,715,197 after also removing
  label-conflicting vectors).
- No flow feature is constant, unlike the original UNB CSVs.
- Timestamps fall between about 11:42 and 20:10 each day. The capture ran from 09:00 to
  17:00 local time (UTC−3), so the stored timestamps are consistent with UTC. They are
  treated as UTC from here on.

## 2. Derived features are exactly consistent

All eight checked identities hold in 100% of applicable rows, for example
`flow_bytes_per_s = total bytes / duration` and `flow_iat_mean = duration / (packets − 1)`.
Durations are in microseconds.

**Consequence for RQ3:** perturbations such as uniform time dilation can recompute
every dependent rate and timing feature exactly, so perturbed flows remain internally
consistent with the exporter's definitions.

## 3. Labels and attack families

There are 27 labels. Monday is entirely benign; each attack family appears on a single
day. 11,979 flows carry an Attempted label, meaning the attack tool opened a connection
but no effective malicious payload was observed (categories 0–6 in
`attempted_breakdown`). Excluding Attempted flows, 505,431 flows are attacks.

| Proposed family | Labels | Day | Effective flows |
|---|---|---|---|
| Brute force | FTP-Patator, SSH-Patator | Tue | 6,933 |
| DoS | DoS Hulk, GoldenEye, Slowloris, Slowhttptest | Wed | 171,634 |
| DDoS | DDoS | Fri | 95,144 |
| Port scan | Portscan, Infiltration - Portscan | Thu, Fri | 230,833 |
| Botnet | Botnet | Fri | 736 |
| Web attack | Brute Force, XSS, SQL Injection | Thu | 104 |
| Infiltration | Infiltration | Thu | 36 |
| Heartbleed | Heartbleed | Wed | 11 |

`Infiltration - Portscan` is grouped with port scanning because it is a port scan run
from the compromised host, and 97 feature vectors covering 88,460 rows appear under
both labels. Treating them as different families would make an "unseen" port scan
trivially recognisable.

## 4. Duplicates

- 384,763 rows (18.3%) repeat an earlier flow-feature vector.
- Repetition is concentrated in scanning: 98.9% of `Portscan` and 91.5% of
  `Infiltration - Portscan` rows repeat a vector already seen with the same label,
  compared with 10.0% of benign rows and 0% for DoS, DDoS and brute force.
- Duplicates are real repeated traffic, not file errors, so they are kept. Their effect
  on evaluation is measured instead (section 6).

## 5. Label conflicts

126 feature vectors appear under more than one label (91,253 rows). After the family
grouping above and the Attempted treatment proposed below, only the conflicts between
benign traffic and port scans remain: 14 vectors covering 2,678 rows (0.13%). No model
using these features can separate those rows; they bound the achievable error.

## 6. Leakage under conventional random splitting

Under a stratified random 80/20 split, the share of test flows whose key also occurs in
training is:

| Key | All test flows | Non-benign test flows |
|---|---|---|
| Identical feature vector | 20.6% | 44.3% |
| Same Flow ID (5-tuple) | 57.1% | 51.6% |
| Same conversation (src, dst, dst port, protocol) | 98.5% | 99.8% |
| Same host pair | 99.0% | 100.0% |

Almost half of the attack flows a randomly split test set contains have an exact copy
in training, so random-split scores partly measure memorisation.

Grouping by conversation or host pair cannot fix this for attacks: every attack flow
shares its host pair with training data, because attack traffic reaches each victim
from a single address behind the capture network's NAT. Separating training and test
attack traffic therefore requires splitting by **time** or by **attack family**.

## 7. Value problems for preprocessing

| Issue | Rows | Proposed handling |
|---|---|---|
| Infinite rates from zero duration | 5 | Treat as missing; impute with statistics fitted on training data |
| Negative `fwd_header_length` / `bwd_header_length` | 309 / 472 | Known exporter defect; treat as missing and impute |
| `icmp_code` / `icmp_type` = −1 | 2,099,373 | Sentinel for non-ICMP flows (603 flows are ICMP); keep as is |
| Undefined forward mean (zero forward packets or non-finite) | 33 | Inspect in M3 before choosing a treatment |

## 8. Decisions proposed for Milestone 3

1. **Attempted flows are relabelled benign** for the binary task, following the
   treatment described by the dataset's recent users, while the original label and
   category are kept for analysis. A sensitivity check excludes them instead.
2. **The family taxonomy in section 3** is adopted. Infiltration and Heartbleed are too
   small to evaluate as held-out families and are reported only descriptively; Web
   attack (104 flows) and Botnet (736) are evaluated with that caveat stated.
3. **Duplicates and label conflicts stay in the data.** Every evaluation additionally
   reports results on the test flows whose feature vector never occurs in training,
   which separates generalisation from memorisation in every split regime.
4. **Split regimes:** the conversation-grouped split is dropped as a primary regime,
   since section 6 shows it cannot separate attack traffic; it is reported only as a
   diagnostic. A time-block split replaces it as the leakage-aware in-distribution
   regime, alongside the duplicate-grouped, day-forward and leave-one-family-out
   regimes.
