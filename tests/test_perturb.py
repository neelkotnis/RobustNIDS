"""Perturbations must equal what the exporter would record for perturbed packets."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from conftest import flow_from_packets, flows_frame
from robustnids.adversarial import perturb
from robustnids.adversarial.constraints import constraint_checks, satisfies_constraints
from robustnids.adversarial.perturb import Perturbation
from robustnids.data import cicids2017 as schema

STD_COLUMNS = {
    "fwd_packet_length_std",
    "bwd_packet_length_std",
    "packet_length_std",
    "flow_iat_std",
    "fwd_iat_std",
    "bwd_iat_std",
}


@st.composite
def packet_lists(draw, max_gap_us: int = 50_000, max_payload: int = 1200):
    """Packets in time order, starting with a forward one; payloads may be 0.

    Gaps are whole microseconds, the exporter's timestamp resolution.
    """
    n = draw(st.integers(2, 12))
    gaps_us = draw(st.lists(st.integers(0, max_gap_us), min_size=n - 1, max_size=n - 1))
    gaps = [gap / 1e6 for gap in gaps_us]
    directions = [
        "f",
        *draw(st.lists(st.sampled_from("fb"), min_size=n - 1, max_size=n - 1)),
    ]
    sizes = draw(
        st.lists(
            st.one_of(st.just(0), st.integers(1, max_payload)), min_size=n, max_size=n
        )
    )
    times = np.cumsum([0.0, *gaps])
    return list(zip(times.tolist(), directions, sizes, strict=True))


@st.composite
def paddable_packet_lists(draw):
    """Packets whose number of forward data packets is known (section 6).

    Either every forward packet carries payload, or only the first is empty,
    like a TCP connection opened by a SYN.
    """
    packets = draw(packet_lists())
    first_empty = draw(st.booleans())
    result = []
    for index, (time, direction, size) in enumerate(packets):
        if direction == "f":
            size = 0 if index == 0 and first_empty else max(size, 1)
        result.append((time, direction, size))
    return result


@st.composite
def syn_opened_packet_lists(draw):
    """Packets whose first forward packet is an empty SYN; later ones arbitrary."""
    packets = draw(packet_lists())
    time, direction, _ = packets[0]
    return [(time, direction, 0), *packets[1:]]


def _frame(packets) -> pd.DataFrame:
    return flows_frame([flow_from_packets(packets, count_first_data_packet=False)])


def _perturb_packets(packets, dilation: float = 1.0, padding: int = 0):
    start = packets[0][0]
    return [
        (
            start + (t - start) * dilation,
            d,
            size + padding if d == "f" and size else size,
        )
        for t, d, size in packets
    ]


def _assert_same_features(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    for column in schema.FLOW_FEATURE_COLUMNS:
        atol = 1e-3 if column in STD_COLUMNS else 1e-6
        np.testing.assert_allclose(
            actual[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            rtol=1e-7,
            atol=atol,
            err_msg=column,
        )


@settings(max_examples=300, deadline=None)
@given(packets=paddable_packet_lists(), padding=st.integers(1, 200))
def test_padding_equals_the_exporter_on_padded_packets(packets, padding) -> None:
    frame = _frame(packets)
    perturbed, applied = perturb.apply(frame, Perturbation(padding=padding))
    assume(applied[0])
    _assert_same_features(perturbed, _frame(_perturb_packets(packets, padding=padding)))
    assert satisfies_constraints(perturbed).all()


@settings(max_examples=300, deadline=None)
@given(packets=syn_opened_packet_lists(), padding=st.integers(1, 200))
def test_padding_under_a13_equals_the_exporter_on_padded_packets(
    packets, padding
) -> None:
    frame = _frame(packets)
    frame["syn_flag_count"] = 1.0
    perturbed, applied = perturb.apply(frame, Perturbation(padding=padding))
    assume(applied[0])  # refused only when no forward packet carries payload
    expected = _frame(_perturb_packets(packets, padding=padding))
    expected["syn_flag_count"] = 1.0
    _assert_same_features(perturbed, expected)


@settings(max_examples=300, deadline=None)
@given(packets=packet_lists(), dilation=st.floats(1.01, 2.0))
def test_dilation_equals_the_exporter_on_slowed_packets(packets, dilation) -> None:
    frame = _frame(packets)
    perturbed, applied = perturb.apply(frame, Perturbation(dilation=dilation))
    assume(applied[0])
    _assert_same_features(
        perturbed, _frame(_perturb_packets(packets, dilation=dilation))
    )
    assert satisfies_constraints(perturbed).all()


@settings(max_examples=300, deadline=None)
@given(
    packets=paddable_packet_lists(),
    dilation=st.floats(1.01, 2.0),
    padding=st.integers(1, 200),
)
def test_combined_perturbation_equals_the_exporter(packets, dilation, padding) -> None:
    frame = _frame(packets)
    perturbed, applied = perturb.apply(frame, Perturbation(dilation, padding))
    assume(applied[0])
    expected = _frame(_perturb_packets(packets, dilation, padding))
    _assert_same_features(perturbed, expected)


@settings(max_examples=200, deadline=None)
@given(packets=packet_lists())
def test_identity_changes_nothing_and_real_flows_satisfy_the_validator(packets) -> None:
    frame = _frame(packets)
    assert satisfies_constraints(frame).all()
    unchanged, applied = perturb.apply(frame, Perturbation())
    assert applied.all()
    pd.testing.assert_frame_equal(unchanged, frame)


@settings(max_examples=200, deadline=None)
@given(
    packets=packet_lists(), dilation=st.floats(1.0, 10.0), padding=st.integers(0, 1460)
)
def test_perturbations_never_shrink_anything_or_touch_counts(
    packets, dilation, padding
) -> None:
    frame = _frame(packets)
    perturbed, _ = perturb.apply(frame, Perturbation(dilation, padding))
    for column in ("flow_duration", "total_length_of_fwd_packet", "flow_iat_max"):
        assert perturbed[column].iloc[0] >= frame[column].iloc[0]
    unchanged = [
        "total_fwd_packet",
        "total_bwd_packets",
        "fwd_act_data_pkts",
        "total_length_of_bwd_packet",
        "bwd_packet_length_max",
        "syn_flag_count",
    ]
    pd.testing.assert_frame_equal(perturbed[unchanged], frame[unchanged])


# Hand-built flows for the eligibility rules (section 6 of the threat model).
WEB_REQUEST = [
    (0.0, "f", 0),
    (0.01, "b", 0),
    (0.02, "f", 0),
    (0.03, "f", 300),
    (0.05, "b", 1200),
    (0.06, "f", 0),
]
SYN_PROBE = [(0.0, "f", 0), (0.0002, "b", 0)]
# The first forward packet is empty and every later one carries data, so the
# number of data packets is known (the exporter's count, n_f - 1).
UPLOAD = [
    (0.0, "f", 0),
    (0.01, "b", 0),
    (0.02, "f", 300),
    (0.03, "f", 500),
    (0.05, "b", 1200),
]


def test_data_packet_count_is_known_only_when_the_rules_determine_it() -> None:
    cases = {
        "every packet has payload": ([(0.0, "f", 50), (0.1, "f", 70)], 2),
        "only the first has payload": ([(0.0, "f", 50), (0.1, "f", 0)], 1),
        "all but one empty packet": ([(0.0, "f", 0), (0.1, "f", 70), (0.2, "f", 9)], 2),
        "no payload": (SYN_PROBE, 0),
        # First and third carry payload; the exporter counts only the third.
        "ambiguous": ([(0.0, "f", 50), (0.1, "f", 0), (0.2, "f", 9)], np.nan),
    }
    frame = flows_frame(
        [flow_from_packets(p, count_first_data_packet=False) for p, _ in cases.values()]
    )
    expected = [count for _, count in cases.values()]
    np.testing.assert_array_equal(perturb.forward_data_packets(frame), expected)


def test_padding_is_refused_without_payload_or_room_in_the_segment() -> None:
    frame = flows_frame(
        [
            flow_from_packets(p, count_first_data_packet=False)
            for p in (UPLOAD, SYN_PROBE)
        ]
    )
    assert perturb.padding_allowed(frame, 64).tolist() == [True, False]
    assert perturb.padding_allowed(frame, 1460 - 500).tolist() == [True, False]
    assert perturb.padding_allowed(frame, 1460 - 499).tolist() == [False, False]


def test_a13_resolves_the_count_for_tcp_flows_opened_by_a_syn() -> None:
    frame = _frame(WEB_REQUEST)
    frame["syn_flag_count"] = 2.0  # SYN and SYN-ACK
    assert perturb.forward_data_packets(frame).tolist() == [1.0]
    assert np.isnan(perturb.forward_data_packets(frame, use_a13=False)).all()
    assert perturb.padding_allowed(frame, 8).all()
    assert not perturb.a13_contradicted(frame).any()


def test_a13_contradictions_are_flows_whose_first_packet_had_payload() -> None:
    flows = [
        [(0.0, "f", 40), (0.1, "f", 60)],  # payload in every forward packet
        [(0.0, "f", 40), (0.1, "b", 0), (0.2, "f", 0)],  # in the first one only
        WEB_REQUEST,  # consistent with an empty first packet
    ]
    frame = flows_frame(
        [flow_from_packets(p, count_first_data_packet=False) for p in flows]
    )
    frame["syn_flag_count"] = 1.0
    assert perturb.a13_contradicted(frame).tolist() == [True, True, False]


def test_padding_is_refused_when_the_first_packet_could_carry_data() -> None:
    # A request flow: SYN, empty ACKs, one data packet. The exporter counts one
    # data packet, but cannot tell whether the uncounted first packet had data.
    frame = _frame(WEB_REQUEST)
    assert np.isnan(perturb.forward_data_packets(frame)).all()
    assert not perturb.padding_allowed(frame, 8).any()


@pytest.mark.parametrize(
    ("packets", "dilation", "reason"),
    [
        (
            [(0.0, "f", 10), (6.0, "b", 10), (6.1, "f", 10)],
            1.01,
            "already has an idle period",
        ),
        (
            [(0.0, "f", 10), (3.0, "b", 10)],
            2.0,
            "a gap would reach the activity timeout",
        ),
    ],
)
def test_dilation_is_refused_when_a_gap_would_cross_a_threshold(
    packets, dilation, reason
) -> None:
    frame = _frame(packets)
    assert not perturb.dilation_allowed(frame, dilation).any(), reason


def test_dilation_is_refused_when_a_bulk_could_break() -> None:
    # Four forward data packets 0.2 s apart form one bulk lasting 0.6 s.
    bulk = [(0.2 * i, "f", 100) for i in range(4)] + [(0.7, "b", 0)]
    frame = _frame(bulk)
    assert frame["fwd_packet_per_bulk_avg"].iloc[0] == 4
    assert perturb.dilation_allowed(frame, 1.6).all()  # bulk span 0.96 s
    assert not perturb.dilation_allowed(frame, 1.7).any()  # bulk span 1.02 s


def test_dilation_is_refused_for_split_tcp_connections_and_long_flows() -> None:
    frame = _frame(WEB_REQUEST)
    assert perturb.dilation_allowed(frame, 2.0).all()
    split = frame.copy()
    split["total_tcp_flow_time"] = split["flow_duration"] * 3
    assert not perturb.dilation_allowed(split, 2.0).any()
    long_flow = frame.copy()
    long_flow["flow_duration"] = 70e6
    assert not perturb.dilation_allowed(long_flow, 2.0).any()


def test_the_validator_rejects_inconsistent_feature_vectors() -> None:
    frame = _frame(WEB_REQUEST)
    for column, factor in (
        ("flow_bytes_per_s", 2.0),
        ("fwd_packet_length_mean", 1.5),
        ("packet_length_variance", 3.0),
    ):
        broken = frame.copy()
        broken[column] *= factor
        failed = constraint_checks(broken).iloc[0]
        assert not satisfies_constraints(broken).any(), column
        assert (~failed).sum() >= 1


def test_perturbation_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="dilation"):
        Perturbation(dilation=0.5)
    with pytest.raises(ValueError, match="padding"):
        Perturbation(padding=-1)


def test_reach_reports_the_share_of_each_family_a_perturbation_can_touch() -> None:
    frame = flows_frame(
        [
            flow_from_packets(p, count_first_data_packet=False)
            for p in (UPLOAD, SYN_PROBE, WEB_REQUEST, UPLOAD)
        ],
        families=["dos", "port_scan", "dos", "benign"],
    )
    table = perturb.reach(frame)

    assert table.loc["dos", "flows"] == 2
    assert table.loc["dos", "padding_8_bytes"] == 0.5  # WEB_REQUEST is ambiguous
    assert table.loc["dos", "known_only_by_a13"] == 0.0  # no SYN flag recorded
    assert table.loc["port_scan", "padding_8_bytes"] == 0.0
    assert table.loc["port_scan", "dilation_2"] == 1.0


@settings(max_examples=200, deadline=None)
@given(
    packets=packet_lists(), dilation=st.floats(1.0, 10.0), padding=st.integers(0, 1460)
)
def test_no_allowed_perturbation_changes_an_invariant_feature(
    packets, dilation, padding
) -> None:
    frame = _frame(packets)
    frame["syn_flag_count"] = 1.0  # let A13 make TCP flows paddable
    perturbed, _ = perturb.apply(frame, Perturbation(dilation, padding))
    invariant = list(perturb.INVARIANT_COLUMNS)
    pd.testing.assert_frame_equal(perturbed[invariant], frame[invariant])


@settings(max_examples=200, deadline=None)
@given(packets=paddable_packet_lists(), padding=st.integers(1, 200))
def test_padding_and_dilation_change_only_their_declared_features(
    packets, padding
) -> None:
    frame = _frame(packets)
    padded = perturb._pad(frame, padding)
    dilated = perturb._dilate(frame, 2.0)
    for result, declared in (
        (padded, set(perturb.SIZE_COLUMNS)),
        (dilated, {*perturb.TIME_COLUMNS, *perturb.RATE_COLUMNS}),
    ):
        changed = {
            column
            for column in schema.FLOW_FEATURE_COLUMNS
            if not np.allclose(result[column], frame[column], equal_nan=True)
        }
        assert changed <= declared
