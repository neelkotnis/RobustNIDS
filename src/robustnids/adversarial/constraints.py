"""Constraint validator: is a flow's feature vector internally consistent?

Every perturbed flow must pass before it is scored (docs/THREAT_MODEL.md,
section 9). The relationships are those confirmed on the real data: the audit's
derived-feature identities and assumptions A2, A4, A5, A6 (subflow and
segment-size features) and A11. A check that is undefined for a flow (for
example a rate of a zero-duration flow) counts as satisfied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MICROSECONDS = 1e6
RTOL = 1e-6


def close(observed: np.ndarray, expected: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Equal up to rounding: relative to the value, or to the size of its terms."""
    tolerance = RTOL * np.abs(expected) + 1e-9 * np.abs(scale) + 1e-9
    return np.abs(observed - expected) <= tolerance


def _squares(count: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.maximum(count - 1, 0) * std**2 + count * mean**2


def constraint_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per relationship; True where it holds or is undefined."""

    def col(name: str) -> np.ndarray:
        return frame[name].to_numpy(dtype=float)

    n_f, n_b = col("total_fwd_packet"), col("total_bwd_packets")
    bytes_f = col("total_length_of_fwd_packet")
    bytes_b = col("total_length_of_bwd_packet")
    total, total_bytes = n_f + n_b, bytes_f + bytes_b
    seconds = col("flow_duration") / MICROSECONDS
    checks: dict[str, np.ndarray] = {}

    def identity(
        name: str,
        observed: np.ndarray,
        expected: np.ndarray,
        defined: np.ndarray,
        scale: np.ndarray | None = None,
    ) -> None:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            holds = close(observed, expected, expected if scale is None else scale)
        checks[name] = ~defined | ~np.isfinite(observed) | holds

    timed = seconds > 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        identity(
            "flow bytes per second",
            col("flow_bytes_per_s"),
            total_bytes / seconds,
            timed,
        )
        identity(
            "flow packets per second", col("flow_packets_per_s"), total / seconds, timed
        )
        identity(
            "forward packets per second", col("fwd_packets_per_s"), n_f / seconds, timed
        )
        identity(
            "backward packets per second",
            col("bwd_packets_per_s"),
            n_b / seconds,
            timed,
        )
        identity(
            "average packet size",
            col("average_packet_size"),
            total_bytes / total,
            total > 0,
        )
        identity(
            "packet length mean",
            col("packet_length_mean"),
            total_bytes / total,
            total > 0,
        )
        identity(
            "forward length mean", col("fwd_packet_length_mean"), bytes_f / n_f, n_f > 0
        )
        identity(
            "backward length mean",
            col("bwd_packet_length_mean"),
            bytes_b / n_b,
            n_b > 0,
        )
        identity(
            "forward segment size",
            col("fwd_segment_size_avg"),
            col("fwd_packet_length_mean"),
            n_f > 0,
        )
        identity(
            "backward segment size",
            col("bwd_segment_size_avg"),
            col("bwd_packet_length_mean"),
            n_b > 0,
        )
        identity(
            "flow gap mean",
            col("flow_iat_mean"),
            col("flow_duration") / (total - 1),
            total > 1,
        )
        identity(
            "packet length variance",
            col("packet_length_variance"),
            col("packet_length_std") ** 2,
            total > 0,
        )
        squares = _squares(
            n_f, col("fwd_packet_length_mean"), col("fwd_packet_length_std")
        ) + _squares(n_b, col("bwd_packet_length_mean"), col("bwd_packet_length_std"))
        pooled = (squares - total * (total_bytes / total) ** 2) / (total - 1)
        identity(
            "pooled variance",
            col("packet_length_variance"),
            pooled,
            total > 1,
            squares / np.maximum(total - 1, 1),
        )

    both = (n_f > 0) & (n_b > 0)
    checks["combined maximum"] = ~both | (
        col("packet_length_max")
        == np.maximum(col("fwd_packet_length_max"), col("bwd_packet_length_max"))
    )
    checks["combined minimum"] = ~both | (
        col("packet_length_min")
        == np.minimum(col("fwd_packet_length_min"), col("bwd_packet_length_min"))
    )
    for direction, count in (("fwd", n_f), ("bwd", n_b)):
        low = col(f"{direction}_packet_length_min")
        mean = col(f"{direction}_packet_length_mean")
        high = col(f"{direction}_packet_length_max")
        slack = RTOL * np.abs(high) + 1e-9
        checks[f"{direction} min <= mean <= max"] = (count == 0) | (
            (low <= mean + slack) & (mean <= high + slack)
        )
    gaps = total > 1
    slack = RTOL * np.abs(col("flow_iat_max")) + 1e-9
    checks["gap min <= mean <= max"] = ~gaps | (
        (col("flow_iat_min") <= col("flow_iat_mean") + slack)
        & (col("flow_iat_mean") <= col("flow_iat_max") + slack)
    )
    for column, amount in (
        ("subflow_fwd_packets", n_f),
        ("subflow_fwd_bytes", bytes_f),
        ("subflow_bwd_packets", n_b),
        ("subflow_bwd_bytes", bytes_b),
    ):
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = np.floor(amount / total)
        checks[f"{column} = total // packets"] = (total == 0) | (
            col(column) == expected
        )
    checks["data packets <= forward packets"] = col("fwd_act_data_pkts") <= n_f
    for direction in ("fwd", "bwd"):
        checks[f"{direction} bulk bytes >= bulk packets"] = col(
            f"{direction}_bytes_per_bulk_avg"
        ) >= col(f"{direction}_packet_per_bulk_avg")
    return pd.DataFrame(checks, index=frame.index)


def satisfies_constraints(frame: pd.DataFrame) -> np.ndarray:
    return constraint_checks(frame).all(axis=1).to_numpy()
