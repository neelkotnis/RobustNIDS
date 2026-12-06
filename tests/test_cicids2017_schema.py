from robustnids.data import cicids2017 as schema


def test_normalise_column_name_handles_rates_and_spacing() -> None:
    assert schema.normalise_column_name("Flow Bytes/s") == "flow_bytes_per_s"
    assert schema.normalise_column_name(" Total Bwd packets ") == "total_bwd_packets"
    assert schema.normalise_column_name("FWD Init Win Bytes") == "fwd_init_win_bytes"


def test_normalised_columns_are_unique() -> None:
    assert len(set(schema.COLUMNS)) == len(schema.RAW_COLUMNS) == 91


def test_column_roles_partition_the_schema() -> None:
    roles = (
        set(schema.IDENTIFIER_COLUMNS)
        | set(schema.TARGET_COLUMNS)
        | set(schema.FLOW_FEATURE_COLUMNS)
    )
    assert roles == set(schema.COLUMNS)
    assert not set(schema.IDENTIFIER_COLUMNS) & set(schema.FLOW_FEATURE_COLUMNS)
    assert "label" not in schema.FLOW_FEATURE_COLUMNS
    assert "timestamp" not in schema.FLOW_FEATURE_COLUMNS


def test_explicit_dtypes_refer_to_real_columns() -> None:
    assert set(schema.NON_FLOAT_DTYPES) <= set(schema.COLUMNS)
