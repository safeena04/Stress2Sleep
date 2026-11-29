import numpy as np
import pandas as pd

from app.data.synthetic import SCMConfig, generate
from app.features import FEATURE_SETS, apply_today_stress, build_features, labelled


def _toy():
    dates = pd.date_range("2020-01-01", periods=8, freq="D")
    return pd.DataFrame({
        "participant_id": "p01",
        "date": dates,
        "stress": [2, 3, 4, 4, 5, 1, 3, 2],
        "se_prev": [90, 91, 89, 88, 85, 92, 90, 91],
        "se_next": [91, 89, 88, 85, 92, 90, 91, 93],
    })


def test_target_never_an_input():
    for fs in FEATURE_SETS.values():
        assert "se_next" not in fs


def test_future_does_not_change_past_features():
    d = _toy()
    f1 = build_features(d)
    d2 = d.copy()
    d2.loc[5:, "stress"] = 5           # change the future
    d2.loc[5:, "se_prev"] = 50
    f2 = build_features(d2)
    cols = FEATURE_SETS["full"]
    pd.testing.assert_frame_equal(f1.loc[:4, cols], f2.loc[:4, cols])


def test_stress_dev_uses_only_past_days():
    f = build_features(_toy())
    # day 3 (index 2): past stresses are 2, 3 -> mean 2.5 -> dev = 4 - 2.5
    assert np.isclose(f.loc[2, "stress_dev"], 1.5)
    assert np.isnan(f.loc[0, "stress_dev"])


def test_streak_and_roll3():
    f = build_features(_toy())
    assert list(f["stress_streak"][:6]) == [0, 0, 1, 2, 3, 0]
    assert np.isclose(f.loc[2, "stress_roll3"], 3.0)


def test_apply_today_stress_matches_rebuild():
    d = _toy()
    f = build_features(d)
    d2 = d.copy()
    d2.loc[4, "stress"] = 2
    f2 = build_features(d2)
    wi = apply_today_stress(f.iloc[[4]], 2.0)
    for c in ["stress", "stress_roll3", "stress_delta", "stress_dev", "stress_z", "stress_streak"]:
        assert np.isclose(wi[c].iloc[0], f2.loc[4, c], equal_nan=True), c


def test_missing_days_keep_calendar_lags():
    d = _toy().drop(index=3)       # one unlogged day
    f = build_features(d)
    row = f[f["date"] == pd.Timestamp("2020-01-05")].iloc[0]
    assert np.isnan(row["stress_lag1"])  # yesterday (Jan 4) was not logged


def test_synthetic_pipeline_shapes():
    d = generate(SCMConfig(n_participants=4, n_days=40, seed=1))
    f = labelled(build_features(d))
    assert f["participant_id"].nunique() == 4
    assert f["se_next"].between(50, 100).all()
    assert "true_gain_minus1" in f


def test_ewm_baseline_and_n_past_do_not_depend_on_future():
    d = _toy()
    f1 = build_features(d)
    d2 = d.copy()
    d2.loc[5:, "stress"] = 5           # change the future
    d2.loc[5:, "se_prev"] = 50
    f2 = build_features(d2)
    cols = ["se_baseline_ewm", "se_n_past"]
    pd.testing.assert_frame_equal(f1.loc[:4, cols], f2.loc[:4, cols])
    assert not np.allclose(f1.loc[5:, "se_baseline_ewm"], f2.loc[5:, "se_baseline_ewm"])  # sanity: it does move


def test_ewm_baseline_matches_definition_and_halflife_argument():
    d = _toy()
    f = build_features(d, baseline_halflife=3)
    expected = d["se_prev"].ewm(halflife=3, min_periods=1).mean()
    assert np.allclose(f["se_baseline_ewm"], expected)
    assert list(f["se_n_past"]) == list(range(1, 9))
    # default half-life comes from config
    from app import config
    f7 = build_features(d)
    assert np.allclose(f7["se_baseline_ewm"], d["se_prev"].ewm(halflife=config.BASELINE_HALFLIFE_DAYS,
                                                               min_periods=1).mean())


def test_n_past_counts_only_logged_nights():
    d = _toy()
    d.loc[2, "se_prev"] = np.nan
    f = build_features(d)
    assert list(f["se_n_past"][:4]) == [1, 2, 2, 3]
