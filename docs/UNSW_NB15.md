# Replication on UNSW-NB15 (Milestone 8)

**Status:** Accepted (10 December 2026) and carried out. The decisions left to the
audit are in [decision 0009](decisions/0009-unsw-nb15-labels-features-and-splits.md),
which also explains why E09 was not run; the results are in
[RESULTS.md](RESULTS.md#unsw-nb15-against-cic-ids2017).

Milestone 8 asks whether the findings on CIC-IDS2017 hold on a second, independently
built dataset: the evaluation-protocol findings of E02 (RQ1), the unseen-family and
later-period findings of E03 (RQ2), and, if UNSW-NB15's features allow it, the evasion
findings of E04 (RQ3). The defences of Milestone 7 are out of scope.

## 1. The dataset

UNSW-NB15 was generated in 2015 in the Cyber Range Lab of UNSW Canberra with the IXIA
PerfectStorm tool, which mixes real normal traffic with synthetic attacks. Packets were
captured with tcpdump, and 49 features per flow were computed with Argus, Bro-IDS and
the authors' own algorithms. Each record has a binary label and, for attacks, one of
nine categories: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance,
Shellcode and Worms.

The traffic comes from two runs, on 22 January and 17 February 2015: about 16 hours at
one attack per second, then about 15 hours at ten attacks per second.

It is distributed in two forms:

- **Four full CSV files**, `UNSW-NB15_1.csv` to `UNSW-NB15_4.csv`, with all 2,540,044
  records and every column: source and destination address and port, start and end
  time (`stime`, `ltime`), all features and both labels. They have no header row; the
  names come from `UNSW-NB15_features.csv`.
- **A training and a testing partition** (175,341 and 82,332 records). They omit the
  addresses, ports and timestamps, so they cannot support grouped or time-based splits.

**Proposed decision 1: use the four full CSV files**, downloaded from the official UNSW
project page, with `UNSW-NB15_features.csv`, `UNSW-NB15_LIST_EVENTS.csv` and the
ground-truth file, all recorded in a provenance manifest as for CIC-IDS2017. The
ready-made partitions are not used: their split was not designed against leakage and
they lack the columns our splits need.

Alternatives considered:

- **CIC-UNSW-NB15** (the same captures processed with CICFlowMeter by the Canadian
  Institute for Cybersecurity) would reuse our CIC-IDS2017 features and threat model,
  but its flow counts differ from the original by an order of magnitude for some
  classes (Generic: 4,632 flows against 215,481 records), its extractor would need an
  audit of its own, and a replication on the same extractor would not test whether the
  findings depend on it.
- **NF-UNSW-NB15** (NetFlow versions from the University of Queensland) replaces the
  original features with NetFlow ones: a third feature set, further from both the
  original dataset and our CIC-IDS2017 pipeline.

The data may be used free of charge for academic research; commercial use needs the
authors' agreement. The official page asks for five papers to be cited; the README will
list them all.

## 2. Known problems, to measure rather than assume

There is no corrected release of UNSW-NB15 comparable to the one we use for
CIC-IDS2017, so the audit carries more weight here. Problems reported by others, each to
be measured on our download:

- **Label spelling.** Copies of the full CSVs show more distinct attack-category
  strings than the nine categories (stray spaces, `Backdoor` against `Backdoors`, blank
  values for normal traffic). The audit lists every raw value and its count.
- **Duplicates.** A 2026 study of the official partition found 42.2% of its training
  records to be exact duplicates and 10.4% of test flows also present in training.
  The audit measures exact duplicates and duplicates with conflicting labels in the
  full data, as for CIC-IDS2017.
- **TTL shortcut.** The attacks come from a small set of hosts, and the same study
  reports that a single rule on the source TTL reaches 76.6% accuracy. The audit
  measures how well `sttl`, `dttl` and `ct_state_ttl` alone separate attacks from
  normal traffic.
- **Class sizes.** Generic has 215,481 records and Worms 174; several families are
  small for per-family evaluation.
- **Documentation.** How each attack was run is sparsely documented, and some SCTP
  records are labelled Fuzzers or Exploits.

## 3. What is replicated

| Experiment | Question | CIC-IDS2017 counterpart | Splits |
|---|---|---|---|
| E07 | RQ1: do the evaluation protocols change the conclusions? | E02 | random, duplicate-free random, time-block |
| E08 | RQ2: are unseen families and a later period detected? | E03 and E02's day-forward | leave-one-family-out, period-forward |
| E09 | RQ3: are the models evaded by slowing and padding? *Only if the audit confirms the feature identities (section 5).* | E04 | time-block |

The same four models, default hyperparameters, seeds 42, 43 and 44, and thresholds
chosen on validation benign traffic at false-positive rates of 1% and 0.1%, so that the
two datasets are compared like for like.

**Period-forward** replaces day-forward: train and validate on the January run, test on
the February run. It differs from day-forward in a useful way: the same kinds of attack
recur in both runs (to be confirmed by the audit), at ten times the rate, so it tests
shift in traffic over time rather than only unseen families.

**Leave-one-family-out** holds out each family large enough to evaluate. *After the
audit:* the minimum size, proposed as 1,000 records, which would keep Worms (174) in
training only, as Heartbleed and Infiltration were for CIC-IDS2017.

## 4. Features

UNSW-NB15's features are not CICFlowMeter's, so the CIC-IDS2017 feature sets do not
carry over. Two sets are proposed:

- **behavioural**: all flow features except the identifiers and timestamps (addresses,
  ports, `stime`, `ltime`) and the labels, as for CIC-IDS2017.
- **behavioural without TTL**: the same, also without `sttl`, `dttl` and
  `ct_state_ttl`.

**Proposed decision 2: run E07 and E08 with both feature sets.** If the TTL features are
a shortcut, models will look much better with them, and the comparison measures how
much of the dataset's apparent ease comes from that one artefact. It doubles the runs,
which on 2.5 million records is still a few hours per experiment.

Categorical features (`proto`, `service`, `state`) are one-hot encoded, with categories
learned from the training partition only.

## 5. Whether the evasion attack can be replicated

The CIC-IDS2017 threat model relies on identities measured on that exporter's output
(assumptions A1 to A13). UNSW-NB15's features come from Argus and Bro-IDS, so each
identity must be measured again before E09 is designed. The audit checks, for example:

- whether `sload` and `dload` equal bytes × 8 / duration;
- whether `smeansz` and `dmeansz` equal bytes / packets;
- whether `sintpkt` and `dintpkt` follow from the duration and packet counts;
- whether `ltime` − `stime` matches `dur` at one-second resolution;
- whether `tcprtt` equals `synack` + `ackdat`.

The `ct_*` features count connections among the previous 100 records rather than within
a time window; a time dilation that preserves the order of flows would leave them
unchanged, but this needs checking.

**Proposed decision 3: E09 runs only if the identities needed for exact recomputation
hold on at least 99.9% of flows**, as A1 to A13 did; otherwise Milestone 8 reports why
the attack cannot be replicated faithfully, rather than running an approximate one.

## 6. Code

The pipeline becomes dataset-aware without changing anything for CIC-IDS2017, so E01
to E06 still reproduce from their configurations:

- a `robustnids.data.unsw_nb15` module with the schema, label normalisation and family
  mapping, beside `robustnids.data.cicids2017`;
- a `--dataset` option on the data, audit and split commands, defaulting to
  `cicids2017_improved`;
- an optional `dataset` key in experiment configurations, with the same default;
- outputs under `data/processed/unsw_nb15/`, `data/splits/unsw_nb15/` and
  `reports/*/unsw_nb15/`.

## 7. Stages

1. Review and accept this plan.
2. Download the files; record the manifest; ingest to Parquet; audit (labels,
   duplicates, timestamps, the two runs, TTL separability, feature identities).
3. A decision record for label handling, the family-size threshold, the feature sets
   and whether E09 runs.
4. Splits and configurations; E07 and E08 run on Neel's machine; E09 if accepted.
5. Results in `docs/RESULTS.md`, a cross-dataset comparison, README and roadmap.

## 8. Decisions requested at review

1. Use the four full CSV files from the official page (section 1).
2. Run E07 and E08 with and without the TTL features (section 4).
3. Run E09 only if the feature identities hold on at least 99.9% of flows (section 5).

## Sources

- Official dataset page and terms of use: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Moustafa and Slay, "UNSW-NB15: a comprehensive data set for network intrusion
  detection systems," MilCIS 2015.
- Two-run capture schedule: COMIDDS dataset catalogue (Fraunhofer FKIE),
  https://fkie-cad.github.io/COMIDDS/content/datasets/unsw_nb15
- CIC-UNSW-NB15 and NetFlow variants, with per-class counts: the CASRAI guide to
  UNSW-NB15, https://casrai.org/guides/unsw-nb15
- Duplicates and the TTL rule: N. Morshed, "ML-based Intrusion Detection on
  UNSW-NB15," International Journal of Computer Applications 187(155), November 2026.
