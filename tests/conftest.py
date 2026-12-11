"""Synthetic CIC-IDS2017-shaped test data.

These rows are generated for tests only. They follow the real column layout and
satisfy the exporter's derived-feature identities, but they are not network
traffic and are never used outside the test suite.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from robustnids import provenance, splits
from robustnids.data import cicids2017 as schema
from robustnids.data import labels
from robustnids.data import unsw_nb15 as unsw_schema
from robustnids.data.audit import row_hashes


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


def _consistent_packets(rng: np.random.Generator, attack: bool) -> list:
    """A flow whose forward packets all carry payload, so it may be padded.

    Attacks are fast with small payloads, benign flows slower with larger ones,
    so that both perturbations can move an attack towards benign traffic.
    """
    n = int(rng.integers(3, 10))
    gaps = rng.integers(100, 20_000 if attack else 400_000, n - 1) / 1e6
    directions = ["f", *rng.choice(["f", "b"], n - 1)]
    sizes = rng.integers(1, 200 if attack else 1200, n)
    times = np.cumsum([0.0, *gaps])
    return list(zip(times.tolist(), directions, sizes.tolist(), strict=True))


def make_consistent_capture() -> tuple[pd.DataFrame, splits.LoadedSplit]:
    """A synthetic capture whose flows are consistent with the exporter.

    Perturbing such flows gives flows the constraint validator accepts, as on
    the real data. Returns the flows and their time-block split for seed 1.
    """
    flows = make_capture()
    rng = np.random.default_rng(0)
    consistent = pd.DataFrame(
        [
            flow_from_packets(
                _consistent_packets(rng, attack), count_first_data_packet=False
            )
            for attack in flows["is_attack"]
        ],
        index=flows.index,
    )
    for column in schema.FLOW_FEATURE_COLUMNS:  # floats, as in the real data
        flows[column] = consistent[column].astype(float)
    flows["protocol"] = flows["protocol"].astype("int16")
    hashes = row_hashes(flows, schema.FLOW_FEATURE_COLUMNS)
    built, _ = splits.build_all(flows, 1, feature_hashes=hashes)
    split = next(s for s in built if s.name == "time_block")
    return flows, splits.LoadedSplit(
        name=split.name,
        partition=split.partition,
        seen_in_train=splits.seen_in_train(split.partition, hashes),
        metadata={"params": split.params},
    )


# UNSW-NB15: records as text, in the layout of the official files.

UNSW_JAN = 1_421_927_415  # 22 January 2015, as in the dataset
UNSW_FEB = 1_424_226_001  # 18 February 2015 UTC

# Names as the features file writes them: capitals and a stray space included.
UNSW_FEATURE_FILE_NAMES = [
    {
        "sload": "Sload",
        "dload": "Dload",
        "spkts": "Spkts",
        "dpkts": "Dpkts",
        "sjit": "Sjit",
        "djit": "Djit",
        "stime": "Stime",
        "ltime": "Ltime",
        "sintpkt": "Sintpkt",
        "dintpkt": "Dintpkt",
        "ct_src_ltm": "ct_src_ ltm",
        "label": "Label",
    }.get(name, name)
    for name in unsw_schema.COLUMNS
]


def unsw_record(**overrides: str) -> dict[str, str]:
    """One record as text, consistent with the identities the audit checks."""
    values = {
        "srcip": "59.166.0.2",
        "sport": "62539",
        "dstip": "149.171.126.4",
        "dsport": "53",
        "proto": "udp",
        "state": "CON",
        "dur": "0.001",
        "sbytes": "132",
        "dbytes": "164",
        "sttl": "31",
        "dttl": "29",
        "sloss": "0",
        "dloss": "0",
        "service": "dns",
        "sload": "1056000",
        "dload": "1312000",
        "spkts": "2",
        "dpkts": "2",
        "swin": "0",
        "dwin": "0",
        "stcpb": "0",
        "dtcpb": "0",
        "smeansz": "66",
        "dmeansz": "82",
        "trans_depth": "0",
        "res_bdy_len": "0",
        "sjit": "0",
        "djit": "0",
        "stime": str(UNSW_JAN),
        "ltime": str(UNSW_JAN),
        "sintpkt": "0.5",
        "dintpkt": "0.5",
        "tcprtt": "0",
        "synack": "0",
        "ackdat": "0",
        "is_sm_ips_ports": "0",
        "ct_state_ttl": "0",
        "ct_flw_http_mthd": "0",
        "is_ftp_login": "0",
        "ct_ftp_cmd": "0",
        "ct_srv_src": "3",
        "ct_srv_dst": "3",
        "ct_dst_ltm": "1",
        "ct_src_ltm": "1",
        "ct_src_dport_ltm": "1",
        "ct_dst_sport_ltm": "1",
        "ct_dst_src_ltm": "1",
        "attack_cat": "",
        "label": "0",
    }
    values.update(overrides)
    return values


def unsw_attack(**overrides: str) -> dict[str, str]:
    values = {
        "srcip": "175.45.176.1",
        "sttl": "254",
        "dttl": "252",
        "attack_cat": "Exploits",
        "label": "1",
    }
    return unsw_record(**{**values, **overrides})


UNSW_FILES = [
    [unsw_record(), unsw_record(sport="0x000b", dsport="-"), unsw_attack()],
    [
        unsw_record(stime=str(UNSW_JAN + 60), ltime=str(UNSW_JAN + 60)),
        unsw_attack(attack_cat=" Fuzzers"),
    ],
    [unsw_record(ct_ftp_cmd=" "), unsw_attack(attack_cat="Backdoor"), unsw_attack()],
    [
        unsw_record(stime=str(UNSW_FEB), ltime=str(UNSW_FEB)),
        unsw_attack(stime=str(UNSW_FEB), ltime=str(UNSW_FEB)),
    ],
]


def write_unsw_raw(
    directory: Path, files=UNSW_FILES, names=UNSW_FEATURE_FILE_NAMES
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    features = pd.DataFrame(
        {
            "No.": range(1, len(names) + 1),
            "Name": names,
            "Type ": "x",
            "Description": "y",
        }
    )
    features.to_csv(directory / unsw_schema.FEATURES_FILES[0], index=False)
    for name, rows in zip(unsw_schema.DATA_FILES, files, strict=True):
        lines = [",".join(row[c] for c in unsw_schema.COLUMNS) for row in rows]
        (directory / name).write_text("\n".join(lines) + "\n", encoding="latin-1")
    manifest = provenance.record(
        directory, "unsw_nb15", "https://example.org", date.today()
    )
    manifest_path = directory.parent / "manifest.json"
    provenance.save(manifest, manifest_path)
    return manifest_path


UNSW_FAMILY_CATEGORIES = (
    "Generic",
    "Exploits",
    " Fuzzers ",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    " Shellcode",
    "Worms",
)


def unsw_capture(per_run: int = 720, seed: int = 0) -> list[list[dict[str, str]]]:
    """Records for the four files: two runs, every family, campaigns in blocks.

    Each run spans six hours at one record every 30 seconds. Attacks come in
    campaigns of one family occupying a 20-minute window, mixed with normal
    traffic, and differ from it in size, duration and TTL so models can learn.
    """
    rng = np.random.default_rng(seed)
    runs = []
    for start in (UNSW_JAN, UNSW_FEB):
        rows = []
        for i in range(per_run):
            t = start + 30 * i
            campaign = (i // 40) % len(UNSW_FAMILY_CATEGORIES)
            is_attack = i % 2 == 0 and (i // 40) % 2 == 0
            sbytes = int(
                rng.integers(900, 1500) if is_attack else rng.integers(60, 400)
            )
            spkts = int(rng.integers(2, 10))
            dur = float(rng.uniform(0.5, 3.0) if is_attack else rng.uniform(0.001, 0.2))
            values = {
                "stime": str(t),
                "ltime": str(t + int(dur)),
                "dur": f"{dur:.6f}",
                "sbytes": str(sbytes),
                "spkts": str(spkts),
                "smeansz": str(sbytes // spkts),
                "proto": "tcp" if i % 3 else "udp",
                "service": "http" if i % 5 == 0 else "-",
            }
            if is_attack:
                category = UNSW_FAMILY_CATEGORIES[campaign]
                rows.append(unsw_attack(attack_cat=category, **values))
            else:
                rows.append(unsw_record(**values))
        runs.append(rows)
    half = per_run // 2
    return [runs[0][:half], runs[0][half:], runs[1][:half], runs[1][half:]]
