"""Time dilation and payload padding with exact feature recomputation.

Implements sections 5 and 6 of docs/THREAT_MODEL.md. A perturbation is applied
only where every affected feature can be recomputed exactly from the recorded
ones; elsewhere the flow is left unchanged and reported as not perturbable.
The thresholds are the exporter's, as measured in
reports/adversarial/assumptions/.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from robustnids.data.cicids2017 import FLOW_FEATURE_COLUMNS

MICROSECONDS = 1e6
# Largest TCP payload in one Ethernet frame (1,500-byte MTU minus 40 header bytes).
SEGMENT_PAYLOAD_LIMIT = 1460
ACTIVITY_TIMEOUT_US = 5 * MICROSECONDS  # a longer gap starts an idle period (A7)
BULK_GAP_US = 1 * MICROSECONDS  # a longer gap ends a bulk (A7)
FLOW_TIMEOUT_US = 120 * MICROSECONDS  # a longer flow is split (A8)
TCP = 6

# Spans of time inside the flow: multiplied by the dilation factor.
TIME_COLUMNS = (
    "flow_duration",
    "total_tcp_flow_time",
    "flow_iat_mean",
    "flow_iat_std",
    "flow_iat_max",
    "flow_iat_min",
    "fwd_iat_total",
    "fwd_iat_mean",
    "fwd_iat_std",
    "fwd_iat_max",
    "fwd_iat_min",
    "bwd_iat_total",
    "bwd_iat_mean",
    "bwd_iat_std",
    "bwd_iat_max",
    "bwd_iat_min",
)
# Quantities per unit of time: divided by the dilation factor.
RATE_COLUMNS = (
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "fwd_packets_per_s",
    "bwd_packets_per_s",
    "fwd_bulk_rate_avg",
    "bwd_bulk_rate_avg",
)


# Sizes and size-derived features: recomputed by padding (section 5).
SIZE_COLUMNS = (
    "total_length_of_fwd_packet",
    "fwd_packet_length_max",
    "fwd_packet_length_min",
    "fwd_packet_length_mean",
    "fwd_packet_length_std",
    "fwd_segment_size_avg",
    "subflow_fwd_bytes",
    "packet_length_max",
    "packet_length_min",
    "packet_length_mean",
    "packet_length_std",
    "packet_length_variance",
    "average_packet_size",
    "flow_bytes_per_s",
    "fwd_bytes_per_bulk_avg",
    "fwd_bulk_rate_avg",
)
# Flow features that no allowed perturbation changes: the attacker cannot touch
# them under the threat model. Used by feature hardening (docs/DEFENCES.md, D3).
INVARIANT_COLUMNS = tuple(
    column
    for column in FLOW_FEATURE_COLUMNS
    if column not in {*TIME_COLUMNS, *RATE_COLUMNS, *SIZE_COLUMNS}
)


@dataclass(frozen=True)
class Perturbation:
    """Every gap multiplied by ``dilation``; ``padding`` bytes per data packet."""

    dilation: float = 1.0
    padding: float = 0.0

    def __post_init__(self) -> None:
        if self.dilation < 1:
            raise ValueError(f"dilation must be at least 1, got {self.dilation}")
        if self.padding < 0:
            raise ValueError(f"padding must be at least 0, got {self.padding}")

    @property
    def is_identity(self) -> bool:
        return self.dilation == 1 and self.padding == 0


def _col(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].to_numpy(dtype=float)


def forward_data_packets(frame: pd.DataFrame, use_a13: bool = True) -> np.ndarray:
    """Forward packets carrying payload, or NaN where that number is unknown.

    The exporter's ``fwd_act_data_pkts`` leaves out the flow's first packet (A3),
    so the true number is either that count or one more. It is known when every
    forward packet has payload, when the first packet is the only one with
    payload, when the count already covers all but one empty packet, or, by
    assumption A13, in a TCP flow with a SYN: its first forward packet is the
    SYN, which carries no payload, so the count is exact.
    """
    n_f = _col(frame, "total_fwd_packet")
    counted = _col(frame, "fwd_act_data_pkts")
    has_bytes = _col(frame, "total_length_of_fwd_packet") > 0
    all_data = (n_f > 0) & (_col(frame, "fwd_packet_length_min") > 0)
    only_first = has_bytes & (counted == 0)
    all_but_one = has_bytes & ~all_data & (counted == n_f - 1)
    opened_by_syn = (
        (frame["protocol"].to_numpy() == TCP)
        & (_col(frame, "syn_flag_count") > 0)
        & use_a13
    )
    return np.select(
        [all_data, only_first, all_but_one, ~has_bytes, opened_by_syn],
        [n_f, np.ones_like(n_f), n_f - 1, np.zeros_like(n_f), counted],
        default=np.nan,
    )


def padding_checks(frame: pd.DataFrame, padding: float) -> dict[str, np.ndarray]:
    """Section 6's conditions for padding, by name; all must hold."""
    data_packets = forward_data_packets(frame)
    return {
        "data_packets_known": data_packets > 0,  # NaN compares False
        "fits_in_segment": (
            _col(frame, "fwd_packet_length_max") + padding <= SEGMENT_PAYLOAD_LIMIT
        ),
    }


def padding_allowed(frame: pd.DataFrame, padding: float) -> np.ndarray:
    """Section 6: padding needs a known data-packet count and room in the segment."""
    return np.logical_and.reduce(list(padding_checks(frame, padding).values()))


def longest_bulk_us(frame: pd.DataFrame) -> np.ndarray:
    """Upper bound on how long any one bulk lasts, in microseconds.

    Two packets of a bulk may be several gaps apart, so the bulk threshold must
    bound the bulk's span, not single gaps. No bulk outlasts the flow, nor the
    total time spent in bulks: bulks x (bytes per bulk / bulk rate), where the
    number of bulks is at most the direction's packets / packets per bulk.
    """
    bound = _col(frame, "flow_duration")
    for direction, packets in (
        ("fwd", _col(frame, "total_fwd_packet")),
        ("bwd", _col(frame, "total_bwd_packets")),
    ):
        per_bulk = _col(frame, f"{direction}_packet_per_bulk_avg")
        bulk_bytes = _col(frame, f"{direction}_bytes_per_bulk_avg")
        rate = _col(frame, f"{direction}_bulk_rate_avg")
        usable = (per_bulk > 0) & (rate > 0) & np.isfinite(rate)
        with np.errstate(divide="ignore", invalid="ignore"):
            in_bulks = (packets / per_bulk) * (bulk_bytes / rate) * MICROSECONDS
        bound = np.where(usable, np.minimum(bound, in_bulks), bound)
    return bound


def dilation_checks(frame: pd.DataFrame, dilation: float) -> dict[str, np.ndarray]:
    """Section 6's conditions for time dilation, by name; all must hold.

    No gap may cross a threshold of the exporter after dilation.
    """
    packets = _col(frame, "total_fwd_packet") + _col(frame, "total_bwd_packets")
    largest_gap = dilation * _col(frame, "flow_iat_max")
    has_bulks = (_col(frame, "fwd_packet_per_bulk_avg") > 0) | (
        _col(frame, "bwd_packet_per_bulk_avg") > 0
    )
    duration = _col(frame, "flow_duration")
    tcp = frame["protocol"].to_numpy() == TCP
    tcp_time = _col(frame, "total_tcp_flow_time")
    return {
        "two_or_more_packets": packets >= 2,
        "no_idle_periods": _col(frame, "idle_max") == 0,
        "tcp_span_matches": (~tcp | np.isclose(tcp_time, duration, rtol=1e-9, atol=0)),
        "gaps_below_activity_timeout": largest_gap < ACTIVITY_TIMEOUT_US,
        "bulks_stay_bulks": (
            ~has_bulks | (dilation * longest_bulk_us(frame) <= BULK_GAP_US)
        ),
        "below_flow_timeout": dilation * duration < FLOW_TIMEOUT_US,
    }


def dilation_allowed(frame: pd.DataFrame, dilation: float) -> np.ndarray:
    """Section 6: no gap may cross a threshold of the exporter after dilation."""
    return np.logical_and.reduce(list(dilation_checks(frame, dilation).values()))


def allowed(frame: pd.DataFrame, perturbation: Perturbation) -> np.ndarray:
    result = np.ones(len(frame), dtype=bool)
    if perturbation.padding > 0:
        result &= padding_allowed(frame, perturbation.padding)
    if perturbation.dilation > 1:
        result &= dilation_allowed(frame, perturbation.dilation)
    return result


def _sample_std(
    count: np.ndarray, total: np.ndarray, squares: np.ndarray
) -> np.ndarray:
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    deviation = np.maximum(squares - count * mean**2, 0)
    variance = np.divide(
        deviation, count - 1, out=np.zeros_like(total), where=count > 1
    )
    return np.sqrt(variance)


def _squares(count: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Sum of squared values from a count, mean and sample standard deviation."""
    return np.maximum(count - 1, 0) * std**2 + count * mean**2


def _pad(frame: pd.DataFrame, padding: float) -> pd.DataFrame:
    """Recompute every size feature with ``padding`` bytes per data packet.

    Applies to every row of ``frame``; callers pass only allowed rows.
    """
    out = frame.copy()
    p = float(padding)
    d = forward_data_packets(frame)
    n_f, n_b = _col(frame, "total_fwd_packet"), _col(frame, "total_bwd_packets")
    bytes_f = _col(frame, "total_length_of_fwd_packet")
    bytes_b = _col(frame, "total_length_of_bwd_packet")
    squares_f = _squares(
        n_f, _col(frame, "fwd_packet_length_mean"), _col(frame, "fwd_packet_length_std")
    )
    squares_b = _squares(
        n_b, _col(frame, "bwd_packet_length_mean"), _col(frame, "bwd_packet_length_std")
    )

    new_bytes_f = bytes_f + d * p
    new_squares_f = squares_f + 2 * p * bytes_f + d * p**2
    fwd_max = _col(frame, "fwd_packet_length_max") + p
    fwd_min = np.where(
        d == n_f,
        _col(frame, "fwd_packet_length_min") + p,
        _col(frame, "fwd_packet_length_min"),
    )
    fwd_mean = new_bytes_f / n_f
    out["total_length_of_fwd_packet"] = new_bytes_f
    out["fwd_packet_length_max"] = fwd_max
    out["fwd_packet_length_min"] = fwd_min
    out["fwd_packet_length_mean"] = fwd_mean
    out["fwd_segment_size_avg"] = fwd_mean
    out["fwd_packet_length_std"] = _sample_std(n_f, new_bytes_f, new_squares_f)

    total = n_f + n_b
    total_bytes = new_bytes_f + bytes_b
    # The exporter divides each total by the flow's packet count, rounding down (A6).
    out["subflow_fwd_bytes"] = np.floor(new_bytes_f / total)
    out["packet_length_max"] = np.maximum(fwd_max, _col(frame, "bwd_packet_length_max"))
    out["packet_length_min"] = np.where(
        n_b > 0, np.minimum(fwd_min, _col(frame, "bwd_packet_length_min")), fwd_min
    )
    out["packet_length_mean"] = total_bytes / total
    out["average_packet_size"] = total_bytes / total
    pooled_std = _sample_std(total, total_bytes, new_squares_f + squares_b)
    out["packet_length_std"] = pooled_std
    out["packet_length_variance"] = pooled_std**2

    duration_s = _col(frame, "flow_duration") / MICROSECONDS
    old_rate = _col(frame, "flow_bytes_per_s")
    with np.errstate(over="ignore"):  # sub-microsecond flows give huge rates
        out["flow_bytes_per_s"] = np.divide(
            total_bytes, duration_s, out=old_rate.copy(), where=duration_s > 0
        )

    bulk_packets = _col(frame, "fwd_packet_per_bulk_avg")
    bulk_bytes = _col(frame, "fwd_bytes_per_bulk_avg")
    new_bulk_bytes = np.where(
        bulk_packets > 0, bulk_bytes + p * bulk_packets, bulk_bytes
    )
    out["fwd_bytes_per_bulk_avg"] = new_bulk_bytes
    bulk_rate = _col(frame, "fwd_bulk_rate_avg")
    out["fwd_bulk_rate_avg"] = np.divide(
        bulk_rate * new_bulk_bytes,
        bulk_bytes,
        out=bulk_rate.copy(),
        where=bulk_bytes > 0,
    )
    return out


def _dilate(frame: pd.DataFrame, dilation: float) -> pd.DataFrame:
    """Every gap times ``dilation``: spans scale up, rates scale down."""
    out = frame.copy()
    k = float(dilation)
    for column in TIME_COLUMNS:
        out[column] = _col(frame, column) * k
    for column in RATE_COLUMNS:
        out[column] = _col(frame, column) / k
    return out


def apply(
    frame: pd.DataFrame, perturbation: Perturbation
) -> tuple[pd.DataFrame, np.ndarray]:
    """Perturb every allowed flow; return the flows and which ones changed.

    Flows the perturbation is not allowed for are returned unchanged.
    """
    mask = allowed(frame, perturbation)
    result = frame.copy()
    if perturbation.is_identity or not mask.any():
        return result, mask
    changed = frame.loc[mask]
    if perturbation.padding > 0:
        changed = _pad(changed, perturbation.padding)
    if perturbation.dilation > 1:
        changed = _dilate(changed, perturbation.dilation)
    result.loc[mask, changed.columns] = changed
    return result, mask


def a13_contradicted(frame: pd.DataFrame) -> np.ndarray:
    """TCP flows with a SYN whose sizes rule out an empty first forward packet.

    If the first forward packet is an empty SYN (A13), no such flow can carry
    payload in every forward packet, nor payload in its first packet only.
    """
    n_f = _col(frame, "total_fwd_packet")
    syn = (frame["protocol"].to_numpy() == TCP) & (_col(frame, "syn_flag_count") > 0)
    every_packet = (n_f > 0) & (_col(frame, "fwd_packet_length_min") > 0)
    first_only = (_col(frame, "total_length_of_fwd_packet") > 0) & (
        _col(frame, "fwd_act_data_pkts") == 0
    )
    return syn & (every_packet | first_only)


def reach(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of flows each perturbation may touch, per attack family.

    ``frame`` needs the ``family`` and ``is_attack`` targets. Reported with every
    result, so that a family the attacker cannot perturb is never read as robust.
    """
    data_packets = forward_data_packets(frame)
    a13_only = np.isnan(forward_data_packets(frame, use_a13=False)) & ~np.isnan(
        data_packets
    )
    columns = {
        "padding_count_known": ~np.isnan(data_packets) & (data_packets > 0),
        "padding_count_ambiguous": np.isnan(data_packets),
        "known_only_by_a13": a13_only,
        "padding_8_bytes": padding_allowed(frame, 8),
        "padding_256_bytes": padding_allowed(frame, 256),
        "dilation_1_25": dilation_allowed(frame, 1.25),
        "dilation_2": dilation_allowed(frame, 2.0),
        "dilation_10": dilation_allowed(frame, 10.0),
        "either_at_2_or_256": padding_allowed(frame, 256)
        | dilation_allowed(frame, 2.0),
    }
    shares = pd.DataFrame(columns, index=frame.index)
    shares["a13_contradicted"] = a13_contradicted(frame)
    attacks = frame["is_attack"].to_numpy()
    families = frame["family"].astype("string").where(attacks, "benign")
    table = shares.groupby(families.to_numpy()).mean()
    table.insert(0, "flows", families.value_counts())
    table.index.name = "family"
    return table
