import numpy as np
import pandas as pd
import pytest

from conftest import make_flows
from robustnids.features import preprocess


def _train_and_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    flows = make_flows(60, seed=4)
    return flows.iloc[:40].copy(), flows.iloc[40:].copy()


def test_cleaning_marks_infinite_rates_and_defective_headers_missing() -> None:
    frame = pd.DataFrame(
        {
            "flow_bytes_per_s": [np.inf, 5.0],
            "fwd_header_length": [-20.0, 40.0],
            "icmp_code": [-1.0, -1.0],
        }
    )

    cleaned = preprocess.clean_flow_features(frame)

    assert np.isnan(cleaned.loc[0, "flow_bytes_per_s"])
    assert np.isnan(cleaned.loc[0, "fwd_header_length"])
    assert cleaned.loc[1, "fwd_header_length"] == 40.0
    # -1 is the documented "not ICMP" sentinel, not an error.
    assert (cleaned["icmp_code"] == -1.0).all()


def test_imputation_uses_training_medians_only() -> None:
    train, test = _train_and_test()
    train.loc[train.index[0], "flow_bytes_per_s"] = np.inf
    test.loc[:, "flow_bytes_per_s"] = 1e12  # extreme values must not leak in
    test.loc[test.index[0], "flow_bytes_per_s"] = np.inf

    preprocessor = preprocess.build_preprocessor("behavioural", scaled=False)
    preprocessor.fit(train)
    result = preprocessor.transform(test)

    expected_median = train["flow_bytes_per_s"].replace(np.inf, np.nan).median()
    assert result.iloc[0]["flow_bytes_per_s"] == pytest.approx(expected_median)


def test_scaling_parameters_come_from_training_data() -> None:
    train, test = _train_and_test()

    preprocessor = preprocess.build_preprocessor("behavioural", scaled=True)
    transformed_train = preprocessor.fit_transform(train)

    column = transformed_train["flow_duration"]
    assert column.mean() == pytest.approx(0.0, abs=1e-9)
    assert column.std(ddof=0) == pytest.approx(1.0)
    shifted_test = test.assign(flow_duration=test["flow_duration"] * 1000)
    assert preprocessor.transform(shifted_test)["flow_duration"].mean() > 3


@pytest.mark.parametrize("scaled", [True, False])
def test_each_test_row_is_transformed_independently(scaled: bool) -> None:
    """A transformed row must not depend on which other test rows are present."""
    train, test = _train_and_test()
    preprocessor = preprocess.build_preprocessor("service_aware", scaled=scaled)
    preprocessor.fit(train)

    batch = preprocessor.transform(test)
    single = preprocessor.transform(test.iloc[[3]])

    pd.testing.assert_frame_equal(batch.iloc[[3]], single)


def test_service_ports_are_one_hot_encoded_and_unseen_ports_tolerated() -> None:
    train, test = _train_and_test()
    test.loc[:, "dst_port"] = 31337  # never seen in training

    preprocessor = preprocess.build_preprocessor("service_aware", scaled=True)
    preprocessor.fit(train)
    result = preprocessor.transform(test)

    port_columns = [c for c in result.columns if c.startswith("dst_port_")]
    assert {"dst_port_22", "dst_port_80", "dst_port_443"} <= set(port_columns)
    assert (result[port_columns].sum(axis=1) <= 1).all()


def test_behavioural_set_excludes_identifiers_and_service_fields() -> None:
    columns = preprocess.feature_columns("behavioural")

    assert "dst_port" not in columns
    assert "src_ip" not in columns
    assert "timestamp" not in columns
    assert len(columns) == 81


def test_unknown_feature_set_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown feature set"):
        preprocess.build_preprocessor("everything", scaled=True)


def test_invariant_set_keeps_only_features_the_attacker_cannot_change() -> None:
    from robustnids.adversarial import perturb

    columns = set(preprocess.feature_columns("invariant"))
    changeable = {*perturb.TIME_COLUMNS, *perturb.RATE_COLUMNS, *perturb.SIZE_COLUMNS}
    assert columns
    assert not columns & changeable
    assert columns | changeable == set(preprocess.feature_columns("behavioural"))
