# Threat model for constrained evasion (Milestone 6, RQ3)

**Status:** Accepted (7 December 2026), with the decisions in section 11. Sections 5,
6 and 9 were revised the same day after the exporter's behaviour was measured on the
real data.

RQ3 asks whether constrained, physically interpretable changes to flow features let
malicious flows evade detection. This document fixes what the attacker wants, what they
know, what they can change, and how much change counts. The goal is a threat model
stated in units an attacker controls (seconds of delay, bytes of padding), not distance
bounds in standardised feature space.

## 1. System under attack

- The four detectors from Milestone 5 (logistic regression, random forest, XGBoost,
  MLP) on the `behavioural` feature set: the 81 flow statistics computed by the
  CICFlowMeter version used for the corrected CIC-IDS2017 release, without ports.
- The time-block split, seeds 42, 43 and 44, as in E01 and E02.
- Alert thresholds chosen on validation benign flows for 1% and 0.1% false-positive
  rates, then frozen. The attacker cannot change them.

## 2. Attacker goal

Make individual malicious flows in the test set score below the alert threshold, while
the traffic still carries out the same attack. Each flow is attacked separately. The
attacker never touches benign traffic, so the false-positive rate is unchanged by
construction.

## 3. Attacker knowledge and access

**Primary setting: query access to the detector's score, with unlimited queries.** The
attacker can submit candidate flows and observe the score. Realistic attackers rarely
have this access (Apruzzese et al., 2022), so results in this setting are an upper
bound on what a constrained attacker can achieve: the worst case for the defender.

**Secondary setting, if time allows: transfer.** The attacker crafts perturbations
against a surrogate model trained on the same features and applies them to the target
without querying it.

The attacker knows the feature definitions and the perturbation rules below. They do
not know or change the training data (no poisoning).

## 4. Attacker capabilities

In a CICFlowMeter flow, *forward* is the direction of the first packet. For the attack
families evaluated here the attacker initiates the connection, so forward packets are
the attacker's and backward packets are the victim's (assumption A9 below checks this).

The attacker may apply two perturbations, alone or together:

| Perturbation | Parameter | Physical meaning | Cost to the attacker |
|---|---|---|---|
| **Time dilation** | factor `k ≥ 1` | Every gap between consecutive packets in the flow is multiplied by `k`: the attacker sends more slowly, and responses follow at the same pace | Attack throughput falls to `1/k` |
| **Payload padding** | `p ≥ 0` bytes | Every forward packet that already carries payload gains `p` bytes | `p` extra bytes per data packet |

The attacker may **not**:

- add, remove or reorder packets;
- change TCP flags, window sizes, header lengths, ports or protocols;
- change backward (victim) packets, except that their timing follows dilation;
- pad packets that carry no payload (SYN, bare ACK, FIN, RST), because adding data to
  them changes how the receiver responds;
- change benign traffic.

**Idealisation in time dilation.** Scaling every gap, including the victim's response
times, is exact only if the victim's processing delays scale with the attacker's pace.
In reality a server's processing time is roughly fixed, so real dilation would stretch
forward gaps more than backward ones. Uniform scaling is used because it is the one
timing change whose effect on all flow-level timing statistics can be computed exactly
from the recorded features. Section 10 lists this as a limitation.

## 5. Exact recomputation of features

A perturbed flow is described by recomputing every affected feature exactly from the
recorded features and `(k, p)`. No feature is approximated. If an exact value cannot be
computed for a flow, that perturbation is not allowed for that flow (section 6).

Notation: `n_f`, `n_b` forward and backward packets; `B_f`, `B_b` forward and backward
payload bytes; `Q_f` the sum of squared forward payload sizes, recovered from the mean
and the sample standard deviation (A2); `d` the number of forward packets that carry
payload (section 6 says when it is known).

**Time dilation by `k`:**

| Features | New value |
|---|---|
| `flow_duration`, `total_tcp_flow_time` (A12), all `*_iat_*` (mean, std, max, min, total) | × `k` |
| `flow_bytes_per_s`, `flow_packets_per_s`, `fwd_packets_per_s`, `bwd_packets_per_s`, `*_bulk_rate_avg` | ÷ `k` |
| `active_*`, `idle_*` | stay 0 (dilation is allowed only for flows without idle periods, whose active features are 0) |
| Everything else | unchanged |

**Padding by `p`:**

| Features | New value |
|---|---|
| `total_length_of_fwd_packet` | `B_f + d·p` |
| `fwd_packet_length_max` | `+ p` |
| `fwd_packet_length_min` | `+ p` if `d = n_f`, otherwise unchanged (0, A4) |
| `fwd_packet_length_mean`, `fwd_segment_size_avg` | `(B_f + d·p) / n_f` |
| `subflow_fwd_bytes` | `⌊(B_f + d·p) / (n_f + n_b)⌋` (A6) |
| `fwd_packet_length_std` | sample std from `B_f + d·p` and `Q_f + 2p·B_f + d·p²`, because the padded packets are exactly the non-empty ones |
| `packet_length_*` (both directions), `average_packet_size` | recomputed from the pooled forward and backward sums (A5) |
| `flow_bytes_per_s` | `(B_f + d·p + B_b) / duration` |
| `fwd_bytes_per_bulk_avg` | `+ p × fwd_packet_per_bulk_avg` (A11) |
| `fwd_bulk_rate_avg` | × new bulk bytes ÷ old bulk bytes (bulk durations do not change) |
| Counts (including `fwd_act_data_pkts`), flags, header lengths, window sizes, `fwd_seg_size_min`, all backward features, all timing features | unchanged |

Under both perturbations, padding is applied first and dilation second; the two
commute, because padding changes no timing and dilation changes no sizes.

## 6. Eligibility: when each perturbation is allowed

The rules below follow from the measured behaviour of the exporter (section 9). Each
keeps every recomputed feature exact.

**Padding by `p`** is allowed only if the number `d` of forward packets carrying
payload is known exactly. The exporter's `fwd_act_data_pkts` does not count the flow's
first packet (A3), so `d` is either that count or one more. It is known when:

- every forward packet carries payload (`fwd_packet_length_min > 0`): `d = n_f`;
- there is forward payload but the count is 0: the first packet is the only one,
  `d = 1`;
- some forward packet is empty and the count is `n_f − 1`: `d = n_f − 1`;
- the flow is TCP and contains a SYN: its first forward packet is that SYN, which
  carries no payload (A13), so `d` is the exporter's count.

In addition, `B_f > 0` and `fwd_packet_length_max + p ≤ 1,460` bytes, the largest TCP
payload in one Ethernet frame. Flows whose captured packets already exceed it (merged
segments, A10) cannot be padded.

**Dilation by `k`** is allowed only if the flow has at least two packets, no idle
period, a `total_tcp_flow_time` equal to its duration if it is TCP (A12), and after
dilation:

- its largest gap stays below 5 s, the activity timeout (A7), so no idle period appears;
- if it has bulks, no bulk can last longer than 1 s, the bulk threshold (A7), so no
  bulk breaks. Two packets of one bulk may be several gaps apart, so the bound is on a
  bulk's span: at most the flow's duration, and at most the total time spent in bulks,
  recovered from the bulk rate, bytes and packets per bulk. Dilation only lengthens
  gaps, so it never creates a bulk;
- its duration is below 120 s, the flow timeout (A8), so it is not split.

Gaps that already exceed a threshold stay above it, so bounding the largest gap is
sufficient. Results always report, per family, the share of flows each perturbation can
touch at all. A family the threat model cannot perturb is reported as out of reach, not
as robust.

## 7. Budgets and attack procedure

**Budgets:**

- Dilation: `k ∈ {1, 1.1, 1.25, 1.5, 2, 3, 5, 10}`.
- Padding: `p ∈ {0, 8, 16, 32, 64, 128, 256, 512, 1024}` bytes.
- Combined: every pair on that grid.

**Attack:** for each malicious test flow, evaluate every eligible `(k, p)` on the grid
and keep the cheapest one that scores below the threshold. Cost is ordered by
throughput loss first, then padding bytes. With two parameters the grid search is
exhaustive, so within the grid it is the optimal attack against every model, including
the tree ensembles that gradient-based attacks cannot handle. It needs at most 72
queries per flow.

**Campaign variant:** one `(k, p)` per attack family, chosen to evade the most flows.
A real campaign applies one setting to all its traffic, so this is the more realistic
of the two.

## 8. Measurements

Per model, attack family, seed and threshold:

- **Robust recall:** share of malicious flows still detected after the attack, as a
  function of the budget limit.
- **Evasion rate:** share of originally detected flows that the attack makes evade.
- **Cost of evasion:** the smallest `k` and `p` needed, as distributions over flows.
- **Eligibility:** share of flows each perturbation can touch.

Benign flows are never modified, so the false-positive rate stays as measured in
Milestone 5.

## 9. Validation

- **Constraint validator.** One function checks that a feature vector is internally
  consistent: every identity in the data audit (rates, means, variance) and every
  relationship confirmed below (A2, A4, A5, A6, A11) holds. Every perturbed flow must
  pass it before it is scored.
- **Property-based tests** (Hypothesis) on synthetic flows built from packets: padding,
  dilation and both together give exactly the features a reference implementation of
  the measured exporter computes from the perturbed packets; `k = 1, p = 0` changes
  nothing; durations and byte totals never decrease; counts, flags and backward sizes
  never change; every output passes the validator.
- **Real-data tests:** for every flow whose number of data packets is known,
  recomputing the size features with `p = 0` reproduces the recorded features; and
  perturbed real flows pass the validator.

### Assumptions about the exporter, as measured

Measured on all 2,099,976 flows by `robustnids adversarial check-assumptions`; the
report is in `reports/adversarial/assumptions/`. The source code of the fixed exporter
was consulted, but where it disagreed with the data (the counting of data packets and
active periods), the data decided. Two rules were found by testing hypotheses against
the data rather than read from the source: the data-packet count (A3) and the subflow
features (A6).

| ID | Assumption | Result |
|---|---|---|
| A1 | Packet lengths count payload bytes | Holds: 99.5% of TCP flows have a zero-length forward packet; the smallest positive length is 1 byte |
| A2 | Standard deviations are sample (`n − 1`) statistics | Holds on every two-packet flow |
| A3 | `fwd_act_data_pkts` counts forward packets with payload | **Fails**: it leaves out the flow's first packet (99.98% of flows whose every forward packet has payload). Padding uses the rule in section 6 instead |
| A4 | `fwd_packet_length_min` is 0 when some forward packet is empty | Holds once A3's correction is applied |
| A5 | The combined `packet_length_*` features pool both directions | Holds on every flow |
| A6 | Subflow features follow from the totals; segment-size averages equal the mean lengths | Segment sizes hold. Subflow features do **not** equal the totals: each is the direction's total divided by the flow's total packet count, rounded down, on every flow. Padding recomputes `subflow_fwd_bytes` with that rule; dilation leaves them unchanged |
| A7 | Timing thresholds | Activity timeout 5 s (the smallest idle period and the largest gap without one are both 5.0 s). Bulk gap 1 s, as in the source; consistent with the data (no flow with bulks has every gap above 1 s) |
| A8 | Flow timeout | 120 s (the longest flow) |
| A9 | Forward packets are the attacker's | Holds for every evaluated family: the external attacker's address for brute force, DoS, DDoS, web attacks and most port scans; the compromised host for the rest; the infected hosts for botnet |
| A10 | Forward payloads fit in one segment | Holds except botnet, where 7.1% of flows contain merged segments up to 23,360 bytes |
| A11 | Bulks contain only packets with payload | Holds on every flow with bulks |
| A12 | `total_tcp_flow_time` is a span inside the flow | Holds for 93.5% of TCP flows, where it equals `flow_duration`, and it is 0 for every other protocol. In the remaining 6.5% it exceeds the flow's duration, so it spans more than the flow (probably the whole TCP connection); dilation is refused there (section 6) |
| A13 | In a TCP flow with a SYN, the first forward packet is that SYN and carries no payload | Consistent with all 1,034,287 such flows: none carries payload in every forward packet, and none only in its first packet, both of which an empty first SYN rules out. These checks cannot detect a flow whose first packet carried payload while a later one was empty and another carried payload, so A13 is supported, not proven |

## 10. Out of scope and limitations

- **Feature space, not problem space.** Perturbations are applied to recorded features,
  not to regenerated packet captures (Pierazzi et al., 2020). Exact recomputation and
  the eligibility rules narrow this gap but do not close it.
- **Whether the attack still works.** Slowing a denial-of-service attack by `k` reduces
  its effect, and a server may time out slow connections. The cost of evasion is
  reported in physical units so readers can judge this; whether the attack still
  succeeds against a real service is not tested.
- **Uniform dilation** (section 4).
- **Assumption A13** (section 9) makes almost every TCP attack flow paddable. It is
  consistent with the data but not proven; without it, padding reaches under 2% of
  attack flows.
- Adding or removing packets, changing flags or ports, poisoning the training data,
  attacking the flow extractor itself, and unconstrained attacks in standardised feature
  space. An unconstrained comparison may be added later as an optional baseline.

## 11. Decisions at review

1. Uniform time dilation is the timing perturbation, with its limitation stated in
   sections 4 and 10.
2. Unlimited query access is the primary setting; transfer is evaluated only if time
   allows.
3. The budget grids in section 7 are used as written.
4. Milestone 6 attacks the time-block split only. The interaction between evasion and
   unseen families belongs to Milestone 7, where defences are measured on both.
