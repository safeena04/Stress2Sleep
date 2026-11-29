"""E11 timing audit and E12 equivalence test."""
import numpy as np
import pandas as pd
import pytest

from app import comparison, timing_audit as T, timing_report
from app.data.synthetic import SCMConfig, generate
from app.evaluation import participant_cv
from app.features import build_features, labelled


def _toy_daily(n_days=12, pid="p01"):
    """One participant, consecutive days; item values encode the day number so the alignment can be read off."""
    days = pd.date_range("2020-01-01", periods=n_days)
    d = pd.DataFrame({"participant_id": pid, "date": days})
    for k, it in enumerate(T.ITEMS):
        d[it] = (np.arange(n_days) + 1) * 10 ** k % 97 + 100 * k      # distinct, day-dependent values
    d["se_prev"] = 80.0 + np.arange(n_days)                           # night ending on the morning of each day
    d["se_next"] = d["se_prev"].shift(-1)
    return d


def test_alignment_inputs_come_from_the_right_days():
    d = _toy_daily()
    f = T.build_alignment_frame(d).set_index("date")
    e = pd.Timestamp("2020-01-08")
    row = f.loc[e]
    day = lambda k: d.set_index("date").loc[e - pd.Timedelta(days=k)]   # noqa: E731
    for it in T.ITEMS:
        assert row[f"A_{it}"] == day(1)[it]                            # A: the day BEFORE the night's morning
        assert row[f"B_{it}"] == day(0)[it]                            # B: the morning after
        for k in range(4):
            assert row[f"C_{it}_lag{k}"] == day(k)[it]                 # C: days e-3 .. e
    assert row["y"] == day(0)["se_prev"]                               # the night that ENDED on the morning of day e
    assert row["C_prev_se"] == day(1)["se_prev"]                       # the previous night
    assert row["baseline"] == pytest.approx(d.set_index("date").loc[:e - pd.Timedelta(days=1), "se_prev"].mean())
    assert not any("sleep_" in c for c in f.columns)                   # sleep_quality / sleep_duration_h never used
    assert len(T.alignment_columns("A")) == 5 and len(T.alignment_columns("B")) == 5 and len(T.alignment_columns("C")) == 21


def test_strict_alignment_and_baseline_do_not_see_the_night_or_later():
    d = _toy_daily()
    f0 = T.build_alignment_frame(d).set_index("date")
    e = pd.Timestamp("2020-01-08")
    d2 = d.copy()
    later = d2["date"] >= e                                            # change day e and everything after it
    d2.loc[later, T.ITEMS] = d2.loc[later, T.ITEMS] + 55
    d2.loc[d2["date"] >= e, "se_prev"] = d2.loc[d2["date"] >= e, "se_prev"] + 9   # incl. the target night itself
    f1 = T.build_alignment_frame(d2).set_index("date")
    assert (f1.loc[e, T.alignment_columns("A")] == f0.loc[e, T.alignment_columns("A")]).all()   # A unchanged
    assert f1.loc[e, "baseline"] == f0.loc[e, "baseline"]              # baseline uses only nights before the target
    assert (f1.loc[e, T.alignment_columns("B")] != f0.loc[e, T.alignment_columns("B")]).all()   # B moves (audit input)
    assert f1.loc[e, "y"] != f0.loc[e, "y"]


def _synthetic_daily(seed=3, n=8, days=110, **kw):
    return generate(SCMConfig(n_participants=n, n_days=days, seed=seed, **kw))


def test_alignments_are_scored_on_identical_rows():
    d = _synthetic_daily(seed=4)
    full = T.build_alignment_frame(d)
    common = T.common_rows(full)
    # each alignment alone would keep more nights than the common set (the selection is genuinely the intersection)
    keep = {a: len(full.dropna(subset=["y"] + T.alignment_columns(a))) for a in T.ALIGNMENTS}
    assert len(common) < max(keep.values()) and len(common) <= min(keep.values())
    assert common[["y"] + [c for a in T.ALIGNMENTS for c in T.alignment_columns(a)]].notna().all().all()
    res = T.run_timing_audit(d, n_boot=40, n_repeats=2)
    assert (res["table"]["n_rows"] == len(common)).all() and res["table"]["model"].nunique() == 7
    oof = res["oof"]
    keys = {m: tuple(zip(g["participant_id"], g["date"])) for m, g in oof.groupby("model")}
    assert len(set(keys.values())) == 1 and len(next(iter(keys.values()))) == len(common)     # same rows, same order
    ys = {m: tuple(np.round(g["se_next"], 8)) for m, g in oof.groupby("model")}
    assert len(set(ys.values())) == 1                                  # and the same outcomes
    assert oof["oof_pred"].notna().all()
    assert res["per_participant_mae"].shape[1] == 7 and res["per_participant_mae"].notna().all().all()


def test_primary_tests_use_holm_over_exactly_two_ridge_comparisons_and_verdict_follows_the_rule():
    res = T.run_timing_audit(_synthetic_daily(seed=5), n_boot=40, n_repeats=2)
    t = res["tests"]
    prim = t[t["family"] == "primary"]
    assert list(prim["comparison"]) == ["B vs A", "C vs A"] and set(prim["model"]) == {"ridge"}
    assert np.allclose(prim["p_holm"], comparison.holm_adjust(prim["wilcoxon_p"]))
    assert (t[t["family"] == "secondary"]["model"] == "random_forest").all()
    assert set(t[t["family"] == "reference"]["comparison"]) == {f"{a} vs personal baseline" for a in "ABC"}
    assert res["verdict"] == T.h1_verdict(t)


def _tests(rows):
    return pd.DataFrame([{"model": m, "comparison": c, "family": f, "mean_mae_diff": d, "p_holm": p}
                         for m, c, f, d, p in rows])


def test_h1_verdict_rule():
    sup = T.h1_verdict(_tests([("ridge", "B vs A", "primary", -0.05, 0.01), ("ridge", "C vs A", "primary", 0.0, 0.9)]))
    assert sup["supported"] and sup["sentence"].startswith("H1 supported: B vs A")
    worse = T.h1_verdict(_tests([("ridge", "B vs A", "primary", 0.05, 0.01), ("ridge", "C vs A", "primary", 0.0, 0.9)]))
    assert not worse["supported"] and "WORSE" in worse["sentence"]
    tie = T.h1_verdict(_tests([("ridge", "B vs A", "primary", -0.05, 0.2), ("ridge", "C vs A", "primary", -0.01, 0.5)]))
    assert not tie["supported"] and "a tie" in tie["sentence"]
    only_secondary = T.h1_verdict(_tests([("ridge", "B vs A", "primary", -0.05, 0.3),
                                          ("random_forest", "B vs A", "secondary", -0.2, 0.001)]))
    assert not only_secondary["supported"]                              # random forest never decides the verdict


def test_baseline_reference_row_is_the_training_mean_fallback_without_history():
    d = _synthetic_daily(seed=6)
    res = T.run_timing_audit(d, n_boot=30, n_repeats=2)
    frame, oof = res["frame"], res["oof"]
    pb = oof[oof["model"] == "personal_baseline"].reset_index(drop=True)
    has = frame["baseline"].notna().to_numpy()
    assert np.allclose(pb.loc[has, "oof_pred"], frame.loc[has, "baseline"])


# ------------------------------------------------------------------------------------------------ E12
def test_cluster_bootstrap_resamples_whole_participants():
    vals = np.concatenate([np.full(50, 1.0), np.full(5, 3.0), np.full(20, 0.0)])
    groups = np.array(["a"] * 50 + ["b"] * 5 + ["c"] * 20)
    boot = T.cluster_bootstrap_mean(vals, groups, n_boot=400, seed=1)
    assert np.array_equal(boot, T.cluster_bootstrap_mean(vals, groups, n_boot=400, seed=1))
    assert boot.min() >= 0.0 and boot.max() <= 3.0
    # only a few distinct values are possible when 3 whole participants are resampled
    assert len(np.unique(np.round(boot, 9))) <= 3 ** 3
    assert abs(np.mean(vals) - 65 / 75) < 1e-12 and abs(boot.mean() - np.mean(vals)) < 0.15
    nan_vals = vals.copy()
    nan_vals[:10] = np.nan
    assert np.isfinite(T.cluster_bootstrap_mean(nan_vals, groups, n_boot=50)).all()


def test_tost_from_bootstrap_p_values_and_conclusion():
    rng = np.random.default_rng(0)
    narrow = rng.normal(0.0, 0.1, 2000)
    r = T.tost_from_bootstrap(narrow, 0.0, bound=0.5)
    assert r["equivalent"] and r["p_lower"] < 0.01 and r["p_upper"] < 0.01 and r["p_tost"] == max(r["p_lower"], r["p_upper"])
    assert -0.5 < r["ci90_lo"] < r["ci90_hi"] < 0.5
    wide = rng.normal(0.1, 0.5, 2000)
    r2 = T.tost_from_bootstrap(wide, 0.1, bound=0.5)
    assert not r2["equivalent"] and r2["p_tost"] > 0.05 and r2["ci90_lo"] < -0.5 < 0.5 < r2["ci90_hi"] + 0.6
    # exact formula
    boot = np.array([-0.6, -0.2, 0.0, 0.3, 0.7])
    r3 = T.tost_from_bootstrap(boot, 0.0, bound=0.5)
    assert r3["p_lower"] == pytest.approx((1 + 1) / 6) and r3["p_upper"] == pytest.approx((1 + 1) / 6)
    assert r3["equivalent"] == (r3["p_tost"] < 0.05) and r3["equivalent"] == (-0.5 < r3["ci90_lo"] and r3["ci90_hi"] < 0.5)


def test_e12_uses_the_e5_estimate_and_separates_a_real_effect_from_a_null():
    null = labelled(build_features(generate(SCMConfig(n_participants=12, n_days=120, seed=11, effect_scale=0.0))))
    r0 = T.run_equivalence(null, bound=0.5, n_boot=400)
    cv = participant_cv(null, {"kind": "ridge"}, calibrate=False)
    assert r0["estimate"] == pytest.approx(cv["metrics"]["est_gain_minus1"], abs=1e-12)    # the E5 quantity
    assert r0["e5_estimate_metric"] == pytest.approx(r0["estimate"], abs=1e-12)
    assert r0["equivalent"] and r0["ci90_lo"] > -0.5 and r0["ci90_hi"] < 0.5
    real = labelled(build_features(generate(SCMConfig(n_participants=12, n_days=120, seed=11, effect_scale=2.0))))
    r1 = T.run_equivalence(real, bound=0.5, n_boot=400)
    assert not r1["equivalent"] and r1["estimate"] > 0.5 and r1["p_lower"] < 0.05 and r1["p_upper"] > 0.05


def test_summaries_are_labelled_state_the_verdict_and_warn_that_b_and_c_are_not_forecasts():
    res = T.run_timing_audit(_synthetic_daily(seed=7), n_boot=40, n_repeats=2)
    text = timing_report.e11_summary(res)
    assert text.startswith("# E11") and "pre-specified" in text and res["verdict"]["sentence"] in text
    assert "must not be used to forecast" in text and "identical rows" in text
    r = T.run_equivalence(labelled(build_features(_synthetic_daily(seed=8))), n_boot=100)
    t12 = timing_report.e12_summary(r, e5_observed=r["estimate"])
    assert t12.startswith("# E12") and "TOST" in t12 and ("is concluded" in t12 or "NOT shown" in t12)
