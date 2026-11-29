"""Tests for the exploratory follow-ups: E9 (both directions) and E10 (calibrated power analysis)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app import comparison, followups, followups_report
from app.data.synthetic import SCMConfig, generate


# ------------------------------------------------------------------------------------------------ E10 helpers
def test_wilson_ci_basic():
    lo, hi = followups.wilson_ci(10, 20)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    assert followups.wilson_ci(0, 20)[0] == 0.0 and followups.wilson_ci(20, 20)[1] == 1.0
    assert all(np.isnan(followups.wilson_ci(0, 0)))


def test_smallest_effect_at_power_grid_and_interpolation():
    pw = pd.DataFrame({"target_gain": [0.0, 0.25, 0.5, 1.0, 1.5], "power": [0.05, 0.2, 0.6, 0.9, 1.0]})
    r = followups.smallest_effect_at_power(pw, 0.8)
    assert r["grid"] == 1.0
    assert r["interpolated"] == pytest.approx(0.5 + (0.8 - 0.6) * 0.5 / 0.3)
    none = followups.smallest_effect_at_power(pw.assign(power=[0.05, 0.1, 0.2, 0.3, 0.4]))
    assert none == {"grid": None, "interpolated": None}


def test_config_for_gain_hits_the_target_and_zero_is_the_exact_null():
    base = SCMConfig(n_participants=16, n_days=60, stress_within_sd=0.7, night_noise_sd=0.25)
    null = followups.config_for_gain(base, 0.0)
    assert null.effect_scale == 0.0
    cfg = followups.config_for_gain(base, 0.5, n_probe=60)
    probe = replace(cfg, n_participants=60, seed=777)
    assert followups.mean_true_gain(probe) == pytest.approx(0.5, abs=0.02)
    bigger = followups.config_for_gain(base, 1.0, n_probe=60)
    assert bigger.effect_scale > cfg.effect_scale
    assert cfg.beta_between == 0.0 and cfg.beta_carry == 0.0   # only today's stress acts, as the gain definition assumes


def test_power_one_simulation_returns_valid_permutation_result():
    cfg = SCMConfig(n_participants=6, n_days=60)
    r = followups.power_one_simulation(cfg.to_dict(), 2.0, sim=0, n_perm=3)
    assert 1 / 4 <= r["p_value"] <= 1.0 and r["n_perm"] == 3
    assert r["realised_true_gain"] > 0 and r["observed_gain"] > 0
    z = followups.power_one_simulation(cfg.to_dict(), 0.0, sim=0, n_perm=3)
    assert z["realised_true_gain"] == pytest.approx(0.0, abs=1e-9)
    # same seed, same data: deterministic
    assert followups.power_one_simulation(cfg.to_dict(), 2.0, sim=0, n_perm=3) == r


def test_run_power_analysis_tiny_end_to_end_and_summary_is_labelled():
    real = generate(SCMConfig(n_participants=6, n_days=60, seed=11))
    res = followups.run_power_analysis(real, gains=(0.0, 1.0), n_sims=2, n_perm=3, n_jobs=1, verbose=False, n_probe=30)
    pw, sims = res["power"], res["sims"]
    assert list(pw["target_gain"]) == [0.0, 1.0] and (pw["n_sims"] == 2).all()
    assert ((pw["power"] >= 0) & (pw["power"] <= 1)).all() and (pw["ci_lo"] <= pw["power"]).all()
    assert len(sims) == 4 and set(sims["detected"]) <= {True, False}
    assert pw.loc[0, "effect_scale"] == 0.0 and pw.loc[1, "effect_scale"] > 0
    text = followups_report.e10_summary(res, observed_pmdata_gain=0.08, observed_pmdata_p=0.3)
    assert text.startswith("# E10") and "Exploratory follow-up" in text
    assert "Smallest effect detected" in text or "No effect size on the grid" in text
    assert "False-positive rate at effect 0" in text and "calibrated" in text.lower()


# ------------------------------------------------------------------------------------------------ E9 timing check
@pytest.fixture()
def fake_pmdata(tmp_path):
    p = tmp_path / "p01"
    (p / "pmsys").mkdir(parents=True)
    (p / "fitbit").mkdir()
    # reports (UTC): day 1 08:30 (after waking at 07:00), day 2 06:00 (BEFORE waking at 07:30), day 3 14:00 and 20:00
    pd.DataFrame({
        "effective_time_frame": ["2020-01-01T08:30:00Z", "2020-01-02T06:00:00Z", "2020-01-03T14:00:00Z",
                                 "2020-01-03T20:00:00Z"],
        "stress": [3, 2, 4, 4], "mood": [3, 3, 3, 3]}).to_csv(p / "pmsys" / "wellness.csv", index=False)
    sleeps = [
        {"dateOfSleep": "2020-01-01", "startTime": "2019-12-31T23:00:00.000", "endTime": "2020-01-01T07:00:00.000",
         "timeInBed": 480, "minutesAsleep": 430, "mainSleep": True},
        {"dateOfSleep": "2020-01-02", "startTime": "2020-01-01T23:30:00.000", "endTime": "2020-01-02T07:30:00.000",
         "timeInBed": 480, "minutesAsleep": 440, "mainSleep": True},
        {"dateOfSleep": "2020-01-03", "startTime": "2020-01-02T23:00:00.000", "endTime": "2020-01-03T07:00:00.000",
         "timeInBed": 480, "minutesAsleep": 450, "mainSleep": True},
        {"dateOfSleep": "2020-01-04", "startTime": "2020-01-03T22:00:00.000", "endTime": "2020-01-04T07:00:00.000",
         "timeInBed": 540, "minutesAsleep": 500, "mainSleep": True},
    ]
    (p / "fitbit" / "sleep.json").write_text(json.dumps(sleeps))
    return tmp_path


def test_report_time_check_hours_and_ordering(fake_pmdata):
    t = followups.report_time_check(fake_pmdata, tz="UTC")
    assert t["n_reports"] == 4 and t["n_participants"] == 1
    h = t["hist"].set_index("hour")["n_reports"]
    assert h[8] == 1 and h[6] == 1 and h[14] == 1 and h[20] == 1 and h.sum() == 4
    assert t["share_05_to_12"] == pytest.approx(0.5) and t["share_12_to_18"] == pytest.approx(0.25)
    assert t["share_18_to_05"] == pytest.approx(0.25)
    # earliest report vs wake-up: day 1 after (08:30 >= 07:00), day 2 before (06:00 < 07:30), day 3 after (14:00 >= 07:00)
    days = t["days"].set_index("date")
    assert days.loc[pd.Timestamp("2020-01-01"), "after_wake"] == 1.0
    assert days.loc[pd.Timestamp("2020-01-02"), "after_wake"] == 0.0
    assert days.loc[pd.Timestamp("2020-01-03"), "after_wake"] == 1.0
    assert t["after_wake_share"] == pytest.approx(2 / 3) and t["n_matched_days"] == 3
    # latest report vs that evening's bedtime: day 3 latest 20:00 <= 22:00 (night ending Jan 4)
    assert days.loc[pd.Timestamp("2020-01-03"), "before_bed"] == 1.0
    assert t["gap_h_median"] == pytest.approx(1.5)


def test_report_time_check_converts_to_local_time(fake_pmdata):
    t = followups.report_time_check(fake_pmdata, tz="Europe/Oslo")     # UTC+1 in January
    h = t["hist"].set_index("hour")["n_reports"]
    assert h[9] == 1 and h[7] == 1 and h[8] == 0


# ------------------------------------------------------------------------------------------------ E9 design / leakage
def _daily(seed=3, n=6, days=80, **kw):
    return generate(SCMConfig(n_participants=n, n_days=days, seed=seed, **kw))


def test_direction_frame_alignment_and_past_only_baselines():
    d = _daily()
    fr = followups.build_direction_frame(d)
    g = d[d.participant_id == d.participant_id.iloc[0]].sort_values("date").set_index("date")
    f = fr[fr.participant_id == d.participant_id.iloc[0]].set_index("date")
    assert f.index.is_monotonic_increasing and (f.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    # target of direction B is the stress reported the NEXT calendar day; predictor of B is the night d -> d+1
    for day in f.index[:-1]:
        nxt = day + pd.Timedelta(days=1)
        a, b = f.loc[day, "stress_next"], g["stress"].get(nxt, np.nan)
        assert (np.isnan(a) and np.isnan(b)) or a == b
        assert (np.isnan(f.loc[day, "se_next"]) and np.isnan(g["se_next"].get(day, np.nan))) or \
            f.loc[day, "se_next"] == g["se_next"].get(day, np.nan)
    # stress_pastmean uses days strictly before d; se_baseline uses nights that ended on or before the morning of d
    day = f.index[30]
    assert f.loc[day, "stress_pastmean"] == pytest.approx(g.loc[g.index < day, "stress"].mean())
    assert f.loc[day, "se_baseline"] == pytest.approx(g.loc[g.index <= day, "se_prev"].mean())


def test_direction_frame_features_do_not_change_when_the_future_changes():
    d = _daily(seed=4)
    fr = followups.build_direction_frame(d)
    cutoff = pd.Timestamp(d["date"].min()) + pd.Timedelta(days=40)
    d2 = d.copy()
    rng = np.random.default_rng(0)
    late = d2["date"] > cutoff + pd.Timedelta(days=1)           # everything after day d+1 for all d <= cutoff
    for c in ["stress", "se_prev", "se_next"]:
        d2.loc[late, c] = rng.uniform(1, 5, late.sum()) if c == "stress" else rng.uniform(60, 99, late.sum())
    fr2 = followups.build_direction_frame(d2)
    cols = ["stress", "se_prev", "se_next", "stress_next", "se_baseline", "stress_pastmean"]
    a = fr[fr["date"] <= cutoff].reset_index(drop=True)
    b = fr2[fr2["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[cols], b[cols])
    # the target for day d+1 is the only thing that may look one day ahead; stress_next at the cutoff may differ only
    # if day cutoff+1 itself changed, which it did not
    assert (fr["participant_id"] == fr2["participant_id"]).all()


def test_run_direction_is_leave_one_participant_out_on_identical_rows():
    d = _daily(seed=5, n=5)
    fr = followups.build_direction_frame(d)
    r = followups.run_direction(fr, "A", "se_next", followups.PREDICTOR_A, followups.CONTROLS_A, "se_baseline")
    assert r["n_participants"] == 5 and len(r["per_participant"]) == 5
    assert list(r["models"]["model"]) == ["population_mean", "personal_baseline", "ridge_controls_only",
                                          "ridge_controls_plus_predictor"]
    assert r["per_participant"].notna().all().all()


def test_both_directions_holm_over_the_two_primary_tests_and_sensitivity_excluded():
    d = _daily(seed=6, n=8, days=90)
    days = pd.DataFrame({"participant_id": d["participant_id"], "date": d["date"],
                         "after_wake": 1.0, "before_bed": 1.0})
    res = followups.run_both_directions(d, timing_days=days)
    t = res["tests"]
    prim = t[t["comparison"].str.endswith("ridge_controls_only") & t["direction"].isin(
        [res["A"]["name"], res["B"]["name"]])]
    assert np.allclose(prim["p_holm_primary"].to_numpy(), comparison.holm_adjust(prim["wilcoxon_p"]))
    assert t.loc[~t.index.isin(prim.index), "p_holm_primary"].isna().all()
    assert len(res["runs"]) == 4 and len(res["slopes"]) == 4
    # all timing flags true -> sensitivity analyses see the same rows as the main ones
    assert res["runs"][2]["n_rows"] <= res["runs"][0]["n_rows"] and res["runs"][3]["n_rows"] <= res["runs"][1]["n_rows"]


def test_direction_a_finds_a_strong_built_in_effect_and_b_does_not():
    d = _daily(seed=8, n=10, days=120, effect_scale=3.0)
    res = followups.run_both_directions(d)
    a = res["tests"][(res["tests"]["direction"] == res["A"]["name"])
                     & res["tests"]["comparison"].str.endswith("ridge_controls_only")].iloc[0]
    b = res["tests"][(res["tests"]["direction"] == res["B"]["name"])
                     & res["tests"]["comparison"].str.endswith("ridge_controls_only")].iloc[0]
    sa = res["slopes"][res["slopes"]["direction"] == res["A"]["name"]].iloc[0]
    assert a["mae_diff"] < 0 and sa["ci_hi"] < 0                     # stress clearly lowers next-night SE here
    assert a["mae_diff"] < b["mae_diff"]                              # and helps more than SE helps predict stress


def test_within_person_slope_recovers_known_slope_and_ignores_between_person_level():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(12):
        x = rng.normal(0, 1, 100)
        rows.append(pd.DataFrame({"participant_id": f"p{i}", "x": x, "c": rng.normal(0, 1, 100),
                                  "y": 10 * i + 0.7 * x + rng.normal(0, 0.5, 100)}))
    d = pd.concat(rows, ignore_index=True)
    r = followups.within_person_slope(d, "y", "x", ["c"], n_boot=200)
    assert r["beta"] == pytest.approx(0.7, abs=0.05) and r["ci_lo"] < 0.7 < r["ci_hi"]
    assert r["n_participants"] == 12


def test_e9_summary_is_labelled_and_reports_hours_first(fake_pmdata):
    d = _daily(seed=9, n=6)
    res = followups.run_both_directions(d)
    text = followups_report.e9_summary(followups.report_time_check(fake_pmdata, tz="UTC"), res)
    assert text.startswith("# E9") and "Exploratory follow-up" in text
    assert text.index("When is stress reported") < text.index("## 3. Results")
    assert "a tie, so the simpler model is preferred" in text or "adds predictive value" in text
    assert "does not say which variable drives the other" in text
