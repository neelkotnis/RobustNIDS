# Threat model for constrained evasion (Milestone 6, RQ3)

**Status:** Accepted (7 December 2026), with the decisions in section 11. Assumptions
A1–A11 are checked on the real data before any attack code is written.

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
from the recorded features. Section 9 lists this as a limitation.

## 5. Exact recomputation of features

A perturbed flow is described by recomputing every affected feature exactly from the
recorded features and `(k, p)`. No feature is approximated. If an exact value cannot be
computed for a flow, that perturbation is not allowed for that flow (section 6).

Notation: `n_f`, `n_b` forward and backward packets; `a` forward packets carrying
payload (`fwd_act_data_pkts`); `B_f`, `B_b` forward and backward payload bytes.

**Time dilation by `k`:**

| Features | New value |
|---|---|
| `flow_duration`, `total_tcp_flow_time`, all `*_iat_*` (mean, std, max, min, total) | × `k` |
| `active_*`, `idle_*` | × `k` |
| `flow_bytes_per_s`, `flow_packets_per_s`, `fwd_packets_per_s`, `bwd_packets_per_s`, `*_bulk_rate_avg` | ÷ `k` |
| Everything else | unchanged |

**Padding by `p`** (only if `a ≥ 1`):

| Features | New value |
|---|---|
| `total_length_of_fwd_packet`, `subflow_fwd_bytes` (if A6 holds) | `+ a·p` |
| `fwd_packet_length_max` | `+ p` |
| `fwd_packet_length_min` | `+ p` if `a = n_f`, otherwise unchanged (0) |
| `fwd_packet_length_mean`, `fwd_segment_size_avg` | `(B_f + a·p) / n_f` |
| `fwd_packet_length_std` | from the sum and sum of squares, both of which update exactly because the padded packets are exactly the non-zero ones (A2, A4) |
| `packet_length_*` (both directions), `average_packet_size` | recomputed from the forward and backward sums |
| `flow_bytes_per_s` | `(B_f + a·p + B_b) / duration` |
| `fwd_bytes_per_bulk_avg` | `+ p × fwd_packet_per_bulk_avg` (A11) |
| `fwd_bulk_rate_avg` | × new bulk bytes ÷ old bulk bytes (bulk durations do not change) |
| Counts, flags, header lengths, window sizes, `fwd_seg_size_min`, all backward features, all timing features | unchanged |

Under both perturbations, padding is applied first and dilation second; the two
commute, because padding changes no timing and dilation changes no sizes.

## 6. Eligibility: when each perturbation is allowed

Flow-level features depend on timing thresholds inside the extractor: a gap above the
activity timeout starts an idle period, gaps within a bulk must stay below a bulk
threshold, and a flow longer than the flow timeout is split. Dilation could push a gap
across a threshold, changing features in ways the recorded statistics cannot predict.
So:

- **Dilation by `k`** is allowed only if the flow has at least two packets,
  `k × flow_iat_max` stays below the smallest timing threshold the extractor uses (A7),
  and `k × flow_duration` stays below the flow timeout (A8). Gaps that were already
  above a threshold stay above it, so only gaps below it can cross; bounding the
  largest gap is sufficient.
- **Padding by `p`** is allowed only if the flow has at least one forward data packet
  and `fwd_packet_length_max + p` stays within one TCP segment (1,460 payload bytes on
  Ethernet, or the largest forward payload observed in the training data if that is
  larger, A10).

Results always report, per family, the share of flows each perturbation can touch at
all. A family the threat model cannot perturb (for example, single-packet port-scan
probes, which have no payload and no gaps) is reported as out of reach, not as robust.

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
  identity in A1–A6 holds. Every perturbed flow must pass it before it is scored.
- **Property-based tests** (Hypothesis) on synthetic flows: `k = 1, p = 0` changes
  nothing; dilation and padding commute; durations and byte totals never decrease;
  counts, flags and backward sizes never change; every output passes the validator.
- **Real-data test:** for every test flow, recomputing the features at `k = 1, p = 0`
  from their components reproduces the recorded features.

### Assumptions to check on the data before any attack code

Each is checked by a generated report on the real data; any that fails changes this
document before code is written.

| ID | Assumption | Check |
|---|---|---|
| A1 | Packet length features count payload bytes, not whole packets | Zero-payload flows (all-SYN probes) have zero length features |
| A2 | Standard deviations are sample (`n − 1`) statistics | Two-packet flows: std equals the absolute difference ÷ √2 |
| A3 | `fwd_act_data_pkts` counts forward packets with payload | It never exceeds `n_f`, and is 0 exactly when `B_f = 0` |
| A4 | `fwd_packet_length_min` is 0 when some forward packet has no payload | It is 0 whenever `a < n_f` |
| A5 | The combined `packet_length_*` features cover both directions | Max equals the larger of the two directional maxima; mean and variance match the pooled sums |
| A6 | Subflow and segment-size features follow from the totals | Subflow totals equal the direction's totals, and segment-size averages equal the mean packet lengths |
| A7 | The extractor's timing thresholds (activity timeout and bulk gap) | Taken from the extractor's source; the activity timeout is cross-checked as the smallest non-zero `idle_min` in the data |
| A8 | The flow timeout | No flow lasts longer than it |
| A9 | Forward packets are the attacker's for every evaluated family | The forward source address is the attacker's in the labelled flows |
| A10 | Forward payloads fit in one segment | The largest forward payload per family |
| A11 | Bulks contain only packets with payload | Average bytes per bulk is at least average packets per bulk wherever bulks exist |

## 10. Out of scope and limitations

- **Feature space, not problem space.** Perturbations are applied to recorded features,
  not to regenerated packet captures (Pierazzi et al., 2020). Exact recomputation and
  the eligibility rules narrow this gap but do not close it.
- **Whether the attack still works.** Slowing a denial-of-service attack by `k` reduces
  its effect, and a server may time out slow connections. The cost of evasion is
  reported in physical units so readers can judge this; whether the attack still
  succeeds against a real service is not tested.
- **Uniform dilation** (section 4).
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
