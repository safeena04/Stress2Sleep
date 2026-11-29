import numpy as np
import pandas as pd

from app.data.synthetic import SCMConfig, calibrate_from_real, estimate_within_slope, generate
from app.evaluation import monotonicity_violation_rate, participant_cv
from app.features import build_features, labelled
from app.modeling import S2SModel


def _feats(**kw):
    return labelled(build_features(generate(SCMConfig(n_participants=6, n_days=80, **kw))))


def test_null_control_has_zero_true_effect():
    d = generate(SCMConfig(n_participants=3, n_days=30, effect_scale=0.0))
    assert np.allclose(d["true_gain_minus1"].dropna(), 0.0)


def test_true_effect_positive_when_stress_hurts():
    d = generate(SCMConfig(n_participants=3, n_days=60, effect_scale=1.0))
    assert d["true_gain_minus1"].dropna().mean() > 0


def test_monotone_model_never_violates():
    f = _feats(seed=3)
    m = S2SModel(kind="hgb_monotone", feature_set="stress_baseline").fit(f, calibrate=False)
    assert monotonicity_violation_rate(m.what_if(f)) == 0.0


def test_conformal_interval_and_probability():
    f = _feats(seed=4)
    m = S2SModel(kind="hgb_monotone").fit(f)
    p, lo, hi = m.predict_interval(f)
    assert (lo <= p).all() and (p <= hi).all()
    pp = m.prob_poor(f)
    assert ((pp >= 0) & (pp <= 1)).all()


def test_cv_runs_and_reports_effect():
    f = _feats(seed=5)
    res = participant_cv(f, {"kind": "hgb_monotone"}, calibrate=False)["metrics"]
    assert res["n_folds"] == 6
    assert "effect_abs_error" in res


def test_calibration_recovers_slope_sign():
    d = generate(SCMConfig(n_participants=10, n_days=120, seed=7))
    assert estimate_within_slope(d) < 0
    cfg = calibrate_from_real(d)
    assert cfg.beta_within > 0 and cfg.n_participants == 10


NEW_KINDS = ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]


def test_each_of_five_kinds_fits_and_predicts_within_range():
    f = _feats(seed=11)
    for kind in NEW_KINDS:
        m = S2SModel(kind=kind).fit(f, calibrate=False)
        p = m.predict(f)
        assert p.shape == (len(f),) and np.isfinite(p).all(), kind
        assert ((p >= 0) & (p <= 100)).all(), kind


def test_mixed_effects_predicts_unseen_participant_and_records_structure():
    f = _feats(seed=12)
    pids = f["participant_id"].unique()
    train, test = f[f.participant_id != pids[0]], f[f.participant_id == pids[0]]
    m = S2SModel(kind="mixed_effects").fit(train, calibrate=False)
    assert m.estimator.re_structure_ in {"slope", "intercept", "fixed_only"}
    assert m.summary()["mixed_re_structure"] == m.estimator.re_structure_
    p = m.predict(test)
    assert len(p) == len(test) and np.isfinite(p).all() and ((p >= 0) & (p <= 100)).all()


def test_mixed_effects_uses_random_effects_for_seen_participants():
    f = _feats(seed=13)
    m = S2SModel(kind="mixed_effects").fit(f, calibrate=False)
    X = m._X(f)
    with_re = m.estimator.predict(X, groups=f["participant_id"].to_numpy())
    fixed_only = m.estimator.predict(X)
    if m.estimator.re_structure_ in {"slope", "intercept"}:
        assert not np.allclose(with_re, fixed_only)


def test_new_kinds_run_in_participant_cv():
    f = _feats(seed=14)
    for kind in ["mixed_effects", "random_forest", "mlp"]:
        res = participant_cv(f, {"kind": kind}, calibrate=False)["metrics"]
        assert res["n_folds"] == 6 and np.isfinite(res["mae"]), kind


# ------------------------------------------------------------------ Task 2: weights
def test_shrunk_baseline_equals_formula():
    from app import config
    f = _feats(seed=21)
    m = S2SModel(kind="personal_baseline_shrunk").fit(f, calibrate=False)
    n = f["se_n_past"].fillna(0.0).to_numpy()
    person = np.where(n > 0, f["se_baseline"].fillna(0.0).to_numpy(), 0.0)
    expected = (n * person + config.SHRINK_K * m.train_mean) / (n + config.SHRINK_K)
    assert np.allclose(m.predict(f), expected)
    assert np.allclose(m._baseline(f, "shrunk"), expected)
    # a brand-new user (no past nights) gets exactly the training mean
    new = f.iloc[[0]].assign(se_n_past=0.0, se_baseline=np.nan)
    assert np.isclose(m.predict(new)[0], m.train_mean)


def test_ewm_baseline_kind_uses_ewm_column():
    f = _feats(seed=22)
    m = S2SModel(kind="personal_baseline_ewm").fit(f, calibrate=False)
    assert np.allclose(m.predict(f), f["se_baseline_ewm"].fillna(m.train_mean))


def test_baseline_modes_drive_anchor_and_feature():
    f = _feats(seed=23)
    for mode in ["expanding", "ewm", "shrunk"]:
        m = S2SModel(kind="ridge", baseline_mode=mode).fit(f, calibrate=False)
        assert np.allclose(m._anchor(f), m._baseline(f))
        assert np.allclose(m._X(f)["se_baseline"], m._baseline(f))
        p = m.predict(f)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 100)).all()
    assert not np.allclose(S2SModel(baseline_mode="ewm")._fit_core(f)._baseline(f),
                           S2SModel(baseline_mode="expanding")._fit_core(f)._baseline(f))


def test_balanced_weights_have_mean_one_and_equalise_participants():
    f = _feats(seed=24)
    f = f[~((f.participant_id == f.participant_id.iloc[0]) & (f.index % 2 == 0))]  # unbalance the people
    w = S2SModel(sample_weighting="balanced")._sample_weights(f)
    assert np.isclose(w.mean(), 1.0)
    totals = pd.Series(w).groupby(f["participant_id"].to_numpy()).sum()
    assert np.allclose(totals, totals.iloc[0])


def test_poor_night_weights_follow_formula_and_have_mean_one():
    from app import config
    f = _feats(seed=25)
    poor = f["se_next"].to_numpy() < config.SE_GOOD_THRESHOLD
    assert 0 < poor.mean() < 1                      # the test needs both kinds of night
    for lam in (1.0, 2.0):
        w = S2SModel(sample_weighting="poor_nights", poor_weight=lam)._sample_weights(f)
        raw = 1.0 + lam * poor
        assert np.isclose(w.mean(), 1.0)
        assert np.allclose(w, raw / raw.mean())     # same relative weights as 1 + lambda * [SE < 85]
        assert np.isclose(w[poor][0] / w[~poor][0], 1.0 + lam)
    assert S2SModel()._sample_weights(f) is None


def test_sample_weights_reach_estimators_and_mixed_effects_skips_them():
    f = _feats(seed=26)
    for kind in ["ridge", "random_forest", "hgb_monotone", "mlp"]:
        a = S2SModel(kind=kind).fit(f, calibrate=False)
        b = S2SModel(kind=kind, sample_weighting="poor_nights", poor_weight=2.0).fit(f, calibrate=False)
        assert b.weight_notes == [], kind
        assert not np.allclose(a.predict(f), b.predict(f)), kind
    m = S2SModel(kind="mixed_effects", sample_weighting="balanced").fit(f, calibrate=False)
    assert any("not applied" in n for n in m.weight_notes)


def test_ensemble_weights_nonnegative_sum_to_one_and_predictions_valid():
    from app.features import apply_today_stress  # noqa: F401
    f = _feats(seed=27)
    m = S2SModel(kind="ensemble").fit(f)
    w = np.array(list(m.ensemble_weights.values()))
    assert list(m.ensemble_weights) == ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]
    assert (w >= 0).all() and np.isclose(w.sum(), 1.0)
    p = m.predict(f)
    assert ((p >= 0) & (p <= 100)).all()
    assert np.isfinite(m.conformal_q) and m.summary()["ensemble_weights"] == m.ensemble_weights
    assert 0.0 <= monotonicity_violation_rate(m.what_if(f)) <= 1.0  # reported, not guaranteed


def test_ensemble_inner_stacking_never_sees_outer_test_participant():
    f = _feats(seed=28)
    pids = f["participant_id"].unique()
    train, test = f[f.participant_id != pids[0]], f[f.participant_id == pids[0]]
    m = S2SModel(kind="ensemble").fit(train, calibrate=False)
    assert len(m._oof) == len(train)            # OOF rows exist only for training rows
    assert np.isfinite(m._oof).all()
    assert np.isfinite(m.predict(test)).all()


def test_mixed_effects_records_slope_sd_and_intercept_slope_corr():
    f = _feats(seed=29)
    m = S2SModel(kind="mixed_effects").fit(f, calibrate=False)
    r = m.summary()["mixed_re_summary"]
    assert m.estimator.re_structure_ == "slope"
    assert r["slope_sd_per_stress_level"] >= 0 and -1.0 <= r["intercept_slope_corr"] <= 1.0
    assert any("slope SD" in n and "intercept-slope corr" in n for n in m.estimator.fit_notes_)


def test_participant_cv_returns_per_fold_info():
    f = _feats(seed=30)
    cv = participant_cv(f, {"kind": "mixed_effects"}, calibrate=False)
    assert len(cv["fold_info"]) == 6
    assert all("mixed_re_summary" in fi and len(fi["held_out"]) == 1 for fi in cv["fold_info"])


# ------------------------------------------------------------ mixed_effects_anchored (post-hoc)
def test_mixed_effects_anchored_drops_baseline_from_fixed_effects_but_keeps_anchor():
    from app.modeling import ENSEMBLE_MEMBERS
    f = _feats(seed=31)
    pids = f["participant_id"].unique()
    train, test = f[f.participant_id != pids[0]], f[f.participant_id == pids[0]]
    m = S2SModel(kind="mixed_effects_anchored").fit(train, calibrate=False)
    assert "se_baseline" not in m.estimator.features and "stress_dev" in m.estimator.features
    assert m.anchor_baseline and np.allclose(m._anchor(test), test["se_baseline"].fillna(m.train_mean))
    assert m.estimator.re_structure_ in {"slope", "intercept"}
    r = m.summary()["mixed_re_summary"]
    assert np.isnan(r["baseline_coef"]) and r["slope_sd_per_stress_level"] >= 0
    p = m.predict(test)                                                         # unseen participant
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 100)).all()
    # the original model keeps the baseline as a fixed effect and reports its coefficient
    orig = S2SModel(kind="mixed_effects").fit(train, calibrate=False)
    assert "se_baseline" in orig.estimator.features and np.isfinite(orig.summary()["mixed_re_summary"]["baseline_coef"])
    assert ENSEMBLE_MEMBERS == ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]


def test_mixed_effects_anchored_recovers_true_stress_effect_on_synthetic_data():
    f = labelled(build_features(generate(SCMConfig(n_participants=10, n_days=120, seed=33))))
    res = participant_cv(f, {"kind": "mixed_effects_anchored"}, calibrate=False)["metrics"]
    assert res["n_folds"] == 10
    assert res["true_gain_minus1"] > 0.5 and res["est_gain_minus1"] > 0
    assert res["effect_abs_error"] < 0.35 * res["true_gain_minus1"]             # within ~a third of the truth
    null = labelled(build_features(generate(SCMConfig(n_participants=10, n_days=120, seed=33, effect_scale=0.0))))
    est0 = participant_cv(null, {"kind": "mixed_effects_anchored"}, calibrate=False)["metrics"]["est_gain_minus1"]
    assert abs(est0) < 0.25                                                    # about zero when stress has no effect
