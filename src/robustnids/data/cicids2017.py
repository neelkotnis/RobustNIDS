"""Schema of the corrected CIC-IDS2017 release (Liu et al., IEEE CNS 2022).

The column list is the exact header found in all five daily CSV files of
``CICIDS2017_improved.zip``. Ingestion fails if a file deviates from it, so any
change in the source data is noticed rather than silently absorbed.
"""

from __future__ import annotations

import re
from datetime import date

DATASET_NAME = "cicids2017_improved"

# Capture dates from the dataset documentation (UNB, 3-7 July 2017).
DAY_DATES: dict[str, date] = {
    "monday": date(2017, 7, 3),
    "tuesday": date(2017, 7, 4),
    "wednesday": date(2017, 7, 5),
    "thursday": date(2017, 7, 6),
    "friday": date(2017, 7, 7),
}

RAW_COLUMNS: tuple[str, ...] = (
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd RST Flags",
    "Bwd RST Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Min",
    "Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWR Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Fwd Segment Size Avg",
    "Bwd Segment Size Avg",
    "Fwd Bytes/Bulk Avg",
    "Fwd Packet/Bulk Avg",
    "Fwd Bulk Rate Avg",
    "Bwd Bytes/Bulk Avg",
    "Bwd Packet/Bulk Avg",
    "Bwd Bulk Rate Avg",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Fwd Act Data Pkts",
    "Fwd Seg Size Min",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
    "ICMP Code",
    "ICMP Type",
    "Total TCP Flow Time",
    "Label",
    "Attempted Category",
)


def normalise_column_name(name: str) -> str:
    """Convert a raw header to snake_case: ``Flow Bytes/s`` -> ``flow_bytes_per_s``."""
    text = name.strip().lower().replace("/", " per ")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


COLUMNS: tuple[str, ...] = tuple(normalise_column_name(c) for c in RAW_COLUMNS)

# Identify a flow, its endpoints and when it happened. These never enter a
# model as behavioural features; they are used for grouping and splitting.
IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "id",
    "flow_id",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "protocol",
    "timestamp",
)
LABEL_COLUMN = "label"
ATTEMPTED_COLUMN = "attempted_category"
TARGET_COLUMNS: tuple[str, ...] = (LABEL_COLUMN, ATTEMPTED_COLUMN)

# Statistics computed by the flow exporter from packet traffic.
FLOW_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    c for c in COLUMNS if c not in IDENTIFIER_COLUMNS and c not in TARGET_COLUMNS
)

# Explicit types for columns that are not floating-point flow statistics.
NON_FLOAT_DTYPES: dict[str, str] = {
    "id": "int64",
    "flow_id": "string",
    "src_ip": "string",
    "src_port": "int32",
    "dst_ip": "string",
    "dst_port": "int32",
    "protocol": "int16",
    "label": "string",
    "attempted_category": "int16",
}
