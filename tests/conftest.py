"""Synthetic CIC-IDS2017-shaped test data.

These rows are generated for tests only. They follow the real column layout and
satisfy the exporter's derived-feature identities, but they are not network
traffic and are never used outside the test suite.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids.data import cicids2017 as schema
from robustnids.data import labels


def read_json(path: Path) -> dict:
    """Read a JSON file as UTF-8 on every platform."""
    return json.loads(path.read_text(encoding="utf-8"))


def make_raw_day(day: str, rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fwd_packets = rng.integers(1, 50, rows)
    bwd_packets = rng.integers(0, 50, rows)
    fwd_bytes = fwd_packets * rng.integers(40, 1500, rows)
    bwd_bytes = bwd_packets * rng.integers(40, 1500, rows)
    duration = rng.integers(1_000, 120_000_000, rows)
    seconds = duration / 1e6
    total_packets = fwd_packets + bwd_packets
    packet_std = rng.uniform(0, 500, rows)

    frame = pd.DataFrame(0.0, index=range(rows), columns=list(schema.RAW_COLUMNS))
    src_ip = [f"192.168.10.{i % 250 + 1}" for i in range(rows)]
    src_port = rng.integers(1024, 65535, rows)
    dst_port = rng.choice([22, 80, 443], rows)
    capture_date = schema.DAY_DATES[day].isoformat()
    frame = frame.assign(
        **{
            "id": np.arange(1, rows + 1),
            "Src IP": src_ip,
            "Src Port": src_port,
            "Dst IP": "192.168.10.50",
            "Dst Port": dst_port,
            "Protocol": 6,
            "Flow ID": [
                f"{s}-192.168.10.50-{sp}-{dp}-6"
                for s, sp, dp in zip(src_ip, src_port, dst_port, strict=True)
            ],
            "Timestamp": [
                f"{capture_date} 12:{i % 60:02d}:00.000001" for i in range(rows)
            ],
            "Flow Duration": duration,
            "Total Fwd Packet": fwd_packets,
            "Total Bwd packets": bwd_packets,
            "Total Length of Fwd Packet": fwd_bytes,
            "Total Length of Bwd Packet": bwd_bytes,
            "Fwd Packet Length Mean": fwd_bytes / fwd_packets,
            "Flow Bytes/s": (fwd_bytes + bwd_bytes) / seconds,
            "Flow Packets/s": total_packets / seconds,
            "Fwd Packets/s": fwd_packets / seconds,
            "Bwd Packets/s": bwd_packets / seconds,
            "Average Packet Size": (fwd_bytes + bwd_bytes) / total_packets,
            "Flow IAT Mean": np.where(
                total_packets > 1, duration / np.maximum(total_packets - 1, 1), 0
            ),
            "Packet Length Std": packet_std,
            "Packet Length Variance": packet_std**2,
            "Label": "BENIGN",
            "Attempted Category": -1,
        }
    )
    return frame


def write_archive(
    path: Path, rows_per_day: int = 20, skip_day: str | None = None
) -> None:
    """Write a zip with one synthetic CSV per capture day."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for offset, day in enumerate(schema.DAY_DATES):
            if day == skip_day:
                continue
            buffer = io.StringIO()
            make_raw_day(day, rows_per_day, seed=offset).to_csv(buffer, index=False)
            archive.writestr(f"{day}.csv", buffer.getvalue())


def make_flows(rows: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic flows in the ingested (normalised) layout, with a day column."""
    frame = make_raw_day("monday", rows, seed)
    frame.columns = list(schema.COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["day"] = pd.Categorical(["monday"] * rows, categories=list(schema.DAY_DATES))
    return frame


ROWS_PER_DAY = 600  # spread evenly over 12:00-20:00, i.e. 75 flows per hour

# (day, start hour, label): each campaign lasts one hour, i.e. twelve 5-minute blocks.
CAMPAIGNS = [
    ("tuesday", 13, "FTP-Patator"),
    ("wednesday", 14, "DoS Hulk"),
    ("thursday", 13, "Infiltration - Portscan"),
    ("thursday", 15, "Web Attack - XSS"),
    ("friday", 13, "Portscan"),
    ("friday", 15, "DDoS"),
    ("friday", 17, "Botnet"),
]


def make_capture() -> pd.DataFrame:
    """Synthetic five-day capture with one-hour attack campaigns."""
    days = []
    for offset, (day, capture_date) in enumerate(schema.DAY_DATES.items()):
        frame = make_raw_day(day, ROWS_PER_DAY, seed=offset)
        frame.columns = list(schema.COLUMNS)
        start = pd.Timestamp(capture_date) + timedelta(hours=12)
        frame["timestamp"] = start + pd.to_timedelta(
            np.arange(ROWS_PER_DAY) * 480 / ROWS_PER_DAY, unit="min"
        )
        frame["day"] = day
        days.append(frame)
    flows = pd.concat(days, ignore_index=True)
    flows["day"] = pd.Categorical(flows["day"], categories=list(schema.DAY_DATES))
    hour = flows["timestamp"].dt.hour
    for day, start_hour, label in CAMPAIGNS:
        flows.loc[(flows["day"] == day) & (hour == start_hour), "label"] = label
    return labels.add_targets(flows)
