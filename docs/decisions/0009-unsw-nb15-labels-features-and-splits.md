# 0009: UNSW-NB15 labels, features, splits and the evasion attack

**Status:** Accepted (10 December 2026)

## Context

[The replication plan](../UNSW_NB15.md) left five questions to the data. The audit
(`reports/data_audit/unsw_nb15/report.md`) measured, on the four full CSV files:

- **2,540,047 records**, not the 2,540,044 stated on the official page: the first three
  files hold 700,001 records each rather than 700,000. 321,283 records are attacks.
- **Two capture runs.** Run 1 (22 to 23 January 2015 UTC: all of file 1 and 387,202
  records of file 2) has 1,087,203 records, 2.0% of them attacks; run 2 (18 February
  2015 UTC: the rest) has 1,452,844, 20.6% attacks. Every attack category occurs in
  both runs.
- **14 spellings of the nine categories.** Normal records have a blank category, and
  only they do; every attack has one. Spaces and spelling differ by run: run 1 writes
  `' Fuzzers'` and `'Backdoors'`, run 2 writes `' Fuzzers '` and `'Backdoor'`. After
  trimming spaces and merging `Backdoor` into `Backdoors`, the counts match the
  documented totals: Generic 215,481, Exploits 44,525, Fuzzers 24,246, DoS 16,353,
  Reconnaissance 13,987, Analysis 2,677, Backdoors 2,329, Shellcode 1,511, Worms 174.
- **Blanks that encode the run.** `ct_flw_http_mthd`, `is_ftp_login` and `ct_ftp_cmd`
  are never blank in run 1 and blank in 92% to 99% of run 2, for normal and attack
  records alike.
- **Duplicates.** 75.7% of attack records and 12.6% of normal records repeat an
  earlier flow-feature vector; 453 vectors (1,879 records) occur with both labels.
- **A TTL shortcut.** Predicting the majority label of each source TTL value is right
  for 98.4% of records, against 87.4% for always predicting normal; `ct_state_ttl`
  alone reaches 98.5%. All attacks come from four hosts, 175.45.176.0 to .3.
- **Feature identities.** Mean packet sizes equal bytes / packets (within rounding)
  and `tcprtt` equals `synack` + `ackdat` in 100% of records; `ltime` − `stime` matches
  `dur` within a second in 99.8%. The loads follow 8 × bytes × (packets − 1) /
  (packets × duration), excluding the first packet, in 97.3% (`sload`) and 96.8%
  (`dload`) of records at a 0.1% tolerance. Inter-packet times cannot be derived from
  the other features (40% and 17%).

## Decision

1. **Families.** A record's family is its `attack_cat` with surrounding spaces removed
   and `Backdoor` read as `Backdoors`; a blank category is normal traffic. The binary
   label is used as given, since it agrees with the category in every record. The raw
   value is kept beside the family, so the mapping can be checked.
2. **Held-out families.** Every family of at least 1,000 records is held out in turn:
   Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoors and Shellcode.
   Worms (174 records) stays in training only and is reported descriptively, as
   Infiltration and Heartbleed are for CIC-IDS2017.
3. **Feature sets.** Both sets exclude identifiers (`srcip`, `sport`, `dstip`,
   `dsport`), times (`stime`, `ltime`) and labels, and also:
   - `stcpb` and `dtcpb`, the TCP initial sequence numbers: random per connection, they
     describe no behaviour and act as connection identifiers;
   - `ct_flw_http_mthd`, `is_ftp_login` and `ct_ftp_cmd`, whose blanks reveal the run
     and with it a tenfold difference in attack prevalence.

   **behavioural** keeps the remaining 36 features (`proto`, `state` and `service`
   one-hot encoded); **behavioural without TTL** also drops `sttl`, `dttl` and
   `ct_state_ttl`, leaving 33.
4. **Splits**, mirroring decision 0004 with the same 70/15/15 fractions and five-minute
   blocks: stratified random, duplicate-grouped, time-block (blocks of `stime`,
   stratified by run and the family dominating each block), leave-one-family-out for
   the eight families above, and **period-forward**: training and validation from run 1
   (80/20 by time block), all of run 2 as test.
5. **E09 is not run.** The criterion accepted in the plan was exact recomputation on at
   least 99.9% of flows. Three gaps remain that the CSV files cannot close:
   - padding adds bytes to data packets, and the files do not say how many packets of a
     TCP flow carry data (CIC-IDS2017 records this; UNSW-NB15 does not);
   - the `ct_*` features count connections among the previous 100, ordered by time
     according to the features file, so slowing a flow may change its own and its
     neighbours' counts in a way the files cannot reproduce;
   - the load identity holds in 97% of records, short of 99.9%; rounding of `dur` to six
     decimals probably explains the rest, but that cannot be confirmed from the data.

   Milestone 8 reports these reasons instead of an approximate attack, which would not
   be comparable with E04.

## Alternatives

- **Fill the three blank features with zero:** keeps them, but zero is also a real
  value in run 1, so filling would hide the run boundary only if blank and zero meant
  the same, which the files cannot confirm.
- **Keep `stcpb` and `dtcpb`:** they are in most published UNSW-NB15 feature sets, but a
  random number can only help a model by identifying connections.
- **A padding-only attack on UDP flows,** where every packet carries data: feasible, but
  a different and much narrower threat model than E04's.

## Consequences

E07 and E08 run with both feature sets, so every UNSW-NB15 result can be read with and
without the TTL shortcut. RQ3 stays a CIC-IDS2017 result; the write-up says why it is
not replicated. The family mapping and record counts above are pinned by real-data
tests, as for CIC-IDS2017.
