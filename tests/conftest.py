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


def _stats(values: list[float]) -> tuple[float, float, float, float]:
    """Max, min, mean and sample std; all 0 for no values."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    array = np.asarray(values, dtype=float)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return float(array.max()), float(array.min()), float(array.mean()), std


def _bulks(packets: list[tuple[float, str, int]], direction: str) -> list[list]:
    """Runs of at least 4 data packets in ``direction``, each within 1 s of the last.

    A data packet in the other direction ends a run; empty packets are ignored.
    """
    runs, current = [], []
    for time, packet_direction, size in packets:
        if size == 0:
            continue
        if packet_direction != direction:
            current = []
            continue
        if current and time - current[-1][0] > 1.0:
            current = []
        current.append((time, size))
        if len(current) == 4:
            runs.append(current)
    return runs


def _bulk_features(packets: list[tuple[float, str, int]], direction: str) -> dict:
    """Bulk averages for ``direction`` ("f" or "b"); empty if it has no bulk."""
    runs = _bulks(packets, direction)
    if not runs:
        return {}
    prefix = "fwd" if direction == "f" else "bwd"
    count = len(runs)
    total_bytes = sum(size for run in runs for _, size in run)
    duration = sum(run[-1][0] - run[0][0] for run in runs)
    return {
        f"{prefix}_bytes_per_bulk_avg": total_bytes / count,
        f"{prefix}_packet_per_bulk_avg": sum(len(run) for run in runs) / count,
        f"{prefix}_bulk_rate_avg": total_bytes / duration if duration > 0 else 0.0,
    }


def flow_from_packets(
    packets: list[tuple[float, str, int]],
    protocol: int = 6,
    count_first_data_packet: bool = True,
) -> dict[str, float]:
    """Flow features computed from packets, as the measured exporter does.

    ``packets`` holds (time in seconds, "f" or "b", payload bytes), in time
    order, starting with a forward packet. Lengths are payloads, standard
    deviations are sample statistics, gaps above 5 s are idle periods, and
    subflow features are each total // all packets. The real exporter leaves
    the first packet out of ``fwd_act_data_pkts``; pass
    ``count_first_data_packet=False`` to match it.
    Header, flag and window features stay 0.
    """
    times = [t for t, _, _ in packets]
    fwd = [size for _, d, size in packets if d == "f"]
    bwd = [size for _, d, size in packets if d == "b"]
    fwd_max, fwd_min, fwd_mean, fwd_std = _stats(fwd)
    bwd_max, bwd_min, bwd_mean, bwd_std = _stats(bwd)
    all_max, all_min, all_mean, all_std = _stats(fwd + bwd)
    gaps = list(np.diff(times) * 1e6)
    duration = (times[-1] - times[0]) * 1e6
    seconds = duration / 1e6

    def rate(amount: float) -> float:
        return amount / seconds if seconds > 0 else 0.0

    def gap_stats(direction: str) -> dict[str, float]:
        own = [t for t, d, _ in packets if d == direction]
        own_gaps = list(np.diff(own) * 1e6)
        high, low, mean, std = _stats(own_gaps)
        return {
            f"{direction}wd_iat_total": float(sum(own_gaps)),
            f"{direction}wd_iat_max": high,
            f"{direction}wd_iat_min": low,
            f"{direction}wd_iat_mean": mean,
            f"{direction}wd_iat_std": std,
        }

    idle = [gap for gap in gaps if gap > 5e6]
    active: list[float] = []
    if idle:
        start = times[0]
        for previous, current in zip(times, times[1:], strict=False):
            if (current - previous) * 1e6 > 5e6:
                if previous > start:
                    active.append((previous - start) * 1e6)
                start = current
    idle_max, idle_min, idle_mean, idle_std = _stats(idle)
    active_max, active_min, active_mean, active_std = _stats(active)
    data_packets = [size for _, d, size in packets if d == "f" and size > 0]
    first_has_data = packets[0][1] == "f" and packets[0][2] > 0
    counted = len(data_packets) - (0 if count_first_data_packet else first_has_data)
    iat_max, iat_min, iat_mean, iat_std = _stats(gaps)

    features = dict.fromkeys(schema.FLOW_FEATURE_COLUMNS, 0.0)
    features.update(
        {
            "flow_duration": duration,
            "total_tcp_flow_time": duration if protocol == 6 else 0.0,
            "total_fwd_packet": len(fwd),
            "total_bwd_packets": len(bwd),
            "total_length_of_fwd_packet": sum(fwd),
            "total_length_of_bwd_packet": sum(bwd),
            "fwd_packet_length_max": fwd_max,
            "fwd_packet_length_min": fwd_min,
            "fwd_packet_length_mean": fwd_mean,
            "fwd_packet_length_std": fwd_std,
            "bwd_packet_length_max": bwd_max,
            "bwd_packet_length_min": bwd_min,
            "bwd_packet_length_mean": bwd_mean,
            "bwd_packet_length_std": bwd_std,
            "packet_length_max": all_max,
            "packet_length_min": all_min,
            "packet_length_mean": all_mean,
            "packet_length_std": all_std,
            "packet_length_variance": all_std**2,
            "flow_bytes_per_s": rate(sum(fwd) + sum(bwd)),
            "flow_packets_per_s": rate(len(packets)),
            "fwd_packets_per_s": rate(len(fwd)),
            "bwd_packets_per_s": rate(len(bwd)),
            "flow_iat_max": iat_max,
            "flow_iat_min": iat_min,
            "flow_iat_mean": iat_mean,
            "flow_iat_std": iat_std,
            "average_packet_size": all_mean,
            "fwd_segment_size_avg": fwd_mean,
            "bwd_segment_size_avg": bwd_mean,
            "fwd_act_data_pkts": counted,
            "subflow_fwd_packets": len(fwd) // len(packets),
            "subflow_fwd_bytes": sum(fwd) // len(packets),
            "subflow_bwd_packets": len(bwd) // len(packets),
            "subflow_bwd_bytes": sum(bwd) // len(packets),
            "idle_max": idle_max,
            "idle_min": idle_min,
            "idle_mean": idle_mean,
            "idle_std": idle_std,
            "active_max": active_max,
            "active_min": active_min,
            "active_mean": active_mean,
            "active_std": active_std,
            **gap_stats("f"),
            **gap_stats("b"),
        }
    )
    features.update(_bulk_features(packets, "f"))
    features.update(_bulk_features(packets, "b"))
    features["protocol"] = protocol
    return features


def flows_frame(
    flows: list[dict[str, float]],
    families: list[str] | None = None,
    sources: list[str] | None = None,
) -> pd.DataFrame:
    """A frame of flows with addresses and targets, ready for the checks."""
    frame = pd.DataFrame(flows).astype(float)  # the real features are floats
    frame["protocol"] = frame["protocol"].astype("int16")
    n = len(frame)
    families = families or ["benign"] * n
    frame["src_ip"] = sources or ["192.168.10.5"] * n
    frame["dst_ip"] = "192.168.10.50"
    frame["family"] = pd.Categorical(families)
    frame["is_attack"] = [family != "benign" for family in families]
    return frame
