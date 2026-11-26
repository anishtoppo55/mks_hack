"""Leakage guarantee of the feature builder, on a small synthetic history (mirrors the notebook's test_leakage)."""
import numpy as np
import pandas as pd
import pytest

from celeris_forecast import features
from celeris_forecast.features import FeatureBuilder, BACKTEST, GROUPS, MONTHS, ORIGINS, TEST_ORIGIN
from celeris_forecast.quality import CheckFailed, Checks


@pytest.fixture
def fb(synthetic):
    with np.errstate(divide="ignore", invalid="ignore"):
        return FeatureBuilder(**synthetic)


def test_builder_shapes(fb):
    assert fb.NS == 10  # 9 history series and 1 cold-start series
    assert fb.Yt.shape == (10, features.M)
    assert np.isfinite(fb.switch_mi).sum() == 1  # the ELA-001 Europe customer switch


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_features_ignore_values_after_the_origin(fb):
    """Replace every value after the origin with noise: only the targets may change."""
    changed = features.leakage_check(fb, BACKTEST[0])
    assert "y" in changed, "the noise did not reach the targets, the test is not meaningful"
    assert set(changed) <= {"y", "y_pc_uplift"}, f"leakage in {set(changed) - {'y', 'y_pc_uplift'}}"


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_leakage_check_records_checks(fb):
    checks = Checks("features")
    features.leakage_check(fb, ORIGINS[3], checks)
    assert [c["passed"] for c in checks.items] == [True, True]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_changing_the_origin_month_changes_features(fb):
    """Control: a change at or before the origin must reach the history features."""
    o = BACKTEST[0]
    ri, ti = fb.grid_rows(o)
    base = fb.build_rows(o, ri, ti, fb.Yh, fb.Yt)
    Yh2 = fb.Yh.copy()
    Yh2[:, o] = np.where(np.isnan(Yh2[:, o]), 1.0, Yh2[:, o] + 1000)
    moved = fb.build_rows(o, ri, ti, Yh2, fb.Yt)
    assert not base["lag_0"].equals(moved["lag_0"])
    assert not base["roll_mean_3"].equals(moved["roll_mean_3"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_hist_features_read_only_up_to_origin(fb):
    o = ORIGINS[5]
    a = fb.hist_features(fb.Yh, o)
    Y2 = fb.Yh.copy()
    Y2[:, o + 1:] = 7777.0
    b = fb.hist_features(Y2, o)
    for k in a:
        if k == "Ylev":
            continue
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    ga, gb = fb.group_features(fb.Yh, o, a), fb.group_features(Y2, o, b)
    for k in ga:
        assert np.array_equal(ga[k], gb[k], equal_nan=True), k


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_seasonal_index_ignores_the_future(fb):
    o = ORIGINS[10]
    Y2 = fb.Yt.copy()
    Y2[:, o + 1:] = 1e6
    for a, b in zip(fb.seasonal_at(fb.Yt, o), fb.seasonal_at(Y2, o)):
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_test_rows_and_columns(fb):
    tk = fb.test_keys()
    test_feat = fb.build_test(tk)
    assert len(test_feat) == len(fb.test)
    assert test_feat["h"].between(1, 19).all()
    assert test_feat["Origin"].eq(MONTHS[TEST_ORIGIN]).all()
    train = fb.build_train(ORIGINS[:2])
    grouped = [c for g in GROUPS.values() for c in g]
    assert sorted(train.columns) == sorted(grouped)
    assert set(test_feat.columns) == set(train.columns) - set(GROUPS["target"])
    assert list(test_feat.columns) == [c for c in train.columns if c not in GROUPS["target"]]


def test_failed_check_raises():
    checks = Checks("features")
    with pytest.raises(CheckFailed):
        checks.check("demo", False, 1, 0)
    assert checks.items[-1]["passed"] is False
