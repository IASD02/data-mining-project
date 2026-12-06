import pytest

from f1dm.features import FEATURE_COLS, build_driver_race
from f1dm.leakage import ALLOWED_FEATURES, POST_RACE_COLS, assert_leak_free
from f1dm.master import build_master


def test_valid_feature_list_passes():
    assert_leak_free(FEATURE_COLS)


def test_post_race_column_is_rejected():
    with pytest.raises(AssertionError, match="post-race"):
        assert_leak_free(["grid", "points"])


def test_unknown_column_is_rejected():
    with pytest.raises(AssertionError, match="whitelist"):
        assert_leak_free(["grid", "my_secret_column"])


def test_feature_cols_have_no_post_race_overlap():
    assert not (set(FEATURE_COLS) & POST_RACE_COLS)


def test_feature_cols_are_allowed():
    assert set(FEATURE_COLS) <= ALLOWED_FEATURES


def test_master_labels_cannot_be_smuggled_in():
    with pytest.raises(AssertionError):
        assert_leak_free(["constructor_form", "finish_tier", "is_dnf"])


def test_built_table_features_are_leak_free():
    df = build_driver_race(build_master())
    model_inputs = [c for c in df.columns if c in FEATURE_COLS]
    assert set(model_inputs) == set(FEATURE_COLS)
    assert_leak_free(model_inputs)
