# Literature

Status values: **to read**, **read**, **cited**. A source is cited in the report only
after it has been read, and its claims are checked against the source itself rather
than against summaries of it.

## Datasets and their known errors

| Reference | Relevance | Status |
|-----------|-----------|--------|
| Sharafaldin, Lashkari, Ghorbani. "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization." ICISSP, 2018. | Original CIC-IDS2017 paper; citation required by the dataset providers. | to read |
| Engelen, Rimmer, Joosen. "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study." IEEE SPW, 2021. | Documents flow-construction and labelling errors; reconstructs or relabels over 20% of traces. | to read |
| Liu, Engelen, Lynar, Essam, Joosen. "Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS2018." IEEE CNS, 2022. | Fully recreated, corrected dataset with published labelling logic; candidate primary dataset. | to read |
| Lanvin et al. "Errors in the CICIDS2017 Dataset and the Significant Differences in Detection Performances It Makes." CRiSIS 2022 (LNCS, 2023). | Further labelling and capture errors, including duplicated traffic. | to read |
| Rosay et al. "Network Intrusion Detection: A Comprehensive Analysis of CIC-IDS2017." ICISSP, 2022. | Feature duplication and calculation errors; LycoSTand re-extraction. | to read |
| Pekar, Jozsa. "Evaluating ML-Based Anomaly Detection Across Datasets of Varied Integrity: A Case Study." Computer Networks 251, 2024. | Compares models across original and corrected CIC-IDS2017 versions. | to read |
| Moustafa, Slay. "UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems." MilCIS, 2015. | Secondary dataset; citation required by the dataset providers. | to read |

## Evaluation pitfalls

| Reference | Relevance | Status |
|-----------|-----------|--------|
| Arp et al. "Dos and Don'ts of Machine Learning in Computer Security." USENIX Security, 2022. | Catalogue of evaluation pitfalls this project's methodology must avoid. Bibliographic details to confirm. | to read |

## Adversarial robustness of intrusion detectors

| Reference | Relevance | Status |
|-----------|-----------|--------|
| Zaro. "Adversarial Robustness Is Not Zero-Day Generalization: A Controlled Evaluation of Flow-Based Intrusion Detectors on Corrected CIC-IDS2017." arXiv:2611.00713, 2026 (preprint). | Closest prior work. Defines this project's positioning; see the project brief. | to read |
| Apruzzese et al. "Modeling Realistic Adversarial Attacks against Network Intrusion Detection Systems." Digital Threats, 2022. | Realistic threat modelling for evasion of intrusion detectors. | to read |
| Pierazzi et al. "Intriguing Properties of Adversarial ML Attacks in the Problem Space." IEEE S&P, 2020. | Feature-space versus problem-space attacks; frames this project's main limitation. | to read |
| Alhussien et al. "Constraining Adversarial Attacks on Network Intrusion Detection Systems: Transferability and Defense Analysis." IEEE TNSM, 2024. | Constrained attacks and defences on intrusion detectors. | to read |
| Kantchelian, Tygar, Joseph. "Evasion and Hardening of Tree Ensemble Classifiers." ICML, 2016. | Exact evasion and hardening of tree ensembles. | to read |
| NIST adversarial machine learning taxonomy (AI 100-2). Edition to confirm. | Standard terminology for the threat model. | to read |

## Claims not to cite

- Figures of 18.3% duplicate feature vectors and 57% cross-split five-tuple overlap,
  attributed in the original project plan to a September 2026 paper. The source has
  not been located, so it is not cited. This project's data audit independently
  measures 18.3% repeated rows and 57.1% Flow ID overlap under a stratified random
  split on the corrected release; the report cites the audit
  (`reports/data_audit/cicids2017_improved/`) for these figures.
