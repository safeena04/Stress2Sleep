"""E13 MMASH sanity check: derivation of the pre-sleep measures and the between-person statistics."""
import numpy as np
import pandas as pd
import pytest

from app import comparison, mmash, mmash_report


# ------------------------------------------------------------------------------------------------ fake MMASH folder
def _sleep(rows):
    cols = ["In Bed Date", "In Bed Time", "Out Bed Date", "Out Bed Time", "Onset Date", "Onset Time", "Latency", "Efficiency",
            "Total Minutes in Bed", "Total Sleep Time (TST)", "Wake After Sleep Onset (WASO)", "Number of Awakenings"]
    recs = []
    for d, t, tib, tst in rows:
        recs.append({"In Bed Date": d, "In Bed Time": t, "Out Bed Date": 2, "Out Bed Time": "08:00", "Onset Date": d,
                     "Onset Time": t, "Latency": 0, "Efficiency": 100 * tst / tib, "Total Minutes in Bed": tib,
                     "Total Sleep Time (TST)": tst, "Wake After Sleep Onset (WASO)": tib - tst, "Number of Awakenings": 1})
    return pd.DataFrame(recs, columns=cols)


def _rr(day1_start="10:00:00", n_min=14 * 60, alt=(0.80, 0.84), bed_day2=None):
    """Alternating intervals 0.80 / 0.84 s (successive difference 0.04 s -> RMSSD 40 ms), one beat per ~0.82 s of clock time."""
    h, m, s = [int(x) for x in day1_start.split(":")]
    t0 = h * 3600 + m * 60 + s
    n = int(n_min * 60 / 0.82)
    secs = (t0 + np.arange(n) * 0.82).astype(int)
    day = secs // 86400 + 1
    clock = secs % 86400
    ibi = np.where(np.arange(n) % 2 == 0, alt[0], alt[1])
    return pd.DataFrame({"ibi_s": ibi, "day": day,
                         "time": [f"{c // 3600:02d}:{c % 3600 // 60:02d}:{c % 60:02d}" for c in clock]})


def _write_user(root, uid, sleep_rows, dsi=30, stai1=40, stai2=42, cortisol=(0.05, 0.08), rr=None, with_saliva=True,
                actigraph_garbage=False):
    d = root / f"user_{uid}"
    d.mkdir(parents=True)
    pd.DataFrame({"Gender": ["F"], "Weight": [60], "Height": [165], "Age": [25]}).to_csv(d / "user_info.csv")
    if sleep_rows is not None:
        _sleep(sleep_rows).to_csv(d / "sleep.csv")
    pd.DataFrame({"MEQ": [50], "STAI1": [stai1], "STAI2": [stai2], "Pittsburgh": [5], "Daily_stress": [dsi],
                  "panas_pos_9+1": [99], "panas_neg_9+1": [99]}).to_csv(d / "questionnaire.csv")
    if with_saliva:
        pd.DataFrame({"SAMPLES": ["before sleep", "wake up"], "Cortisol NORM": list(cortisol),
                      "Melatonin NORM": [1e-8, 2e-8]}, index=[1, 2]).to_csv(d / "saliva.csv")
    (rr if rr is not None else _rr()).rename_axis(None).to_csv(d / "RR.csv")
    if actigraph_garbage:
        (d / "Actigraph.csv").write_text("this,is,not\nvalid,at,all\n")
        (d / "Activity.csv").write_text("garbage")
    return d


# ------------------------------------------------------------------------------------------------ derivations
def test_night_clock_boundaries():
    assert mmash.is_night_clock("18:00") and mmash.is_night_clock("00:46") and mmash.is_night_clock("05:59")
    assert not mmash.is_night_clock("06:00") and not mmash.is_night_clock("17:59") and not mmash.is_night_clock("14:30")


def test_night_outcome_pools_bouts_excludes_daytime_naps_and_gives_the_bed_time():
    s = _sleep([(2, "00:46", 165, 144), (2, "03:57", 213, 196), (1, "14:00", 120, 119)])         # last row = afternoon nap
    o = mmash.night_outcome(s)
    assert o["sleep_efficiency"] == pytest.approx(100 * (144 + 196) / (165 + 213)) and o["n_sleep_rows"] == 2
    assert o["bed_seconds"] == 86400 + 46 * 60                                                   # day 2, 00:46
    assert mmash.night_outcome(_sleep([(1, "22:29", 443, 400)]))["bed_seconds"] == 22 * 3600 + 29 * 60
    none = mmash.night_outcome(_sleep([(1, "14:00", 120, 119)]))
    assert np.isnan(none["sleep_efficiency"]) and none["n_sleep_rows"] == 0
    assert np.isnan(mmash.night_outcome(pd.DataFrame())["sleep_efficiency"])


def test_questionnaire_scores_treat_out_of_range_stai_as_missing():
    q = pd.DataFrame({"STAI1": [41], "STAI2": [0], "Daily_stress": [23]})
    r = mmash.questionnaire_scores(q)
    assert r["dsi"] == 23 and r["stai_state"] == 41 and np.isnan(r["stai_trait"])                # STAI2 = 0 is not a valid score
    assert np.isnan(mmash.questionnaire_scores(pd.DataFrame({"STAI1": [90], "STAI2": [30.0], "Daily_stress": [np.nan]}))["stai_state"])


def test_only_the_before_sleep_cortisol_sample_is_used():
    sal = pd.DataFrame({"SAMPLES": ["before sleep", "wake up"], "Cortisol NORM": [0.03, 0.9]})
    assert mmash.cortisol_before_sleep(sal) == 0.03
    swapped = pd.DataFrame({"SAMPLES": ["wake up", "before sleep"], "Cortisol NORM": [0.9, 0.03]})
    assert mmash.cortisol_before_sleep(swapped) == 0.03                                          # by label, not by position
    assert np.isnan(mmash.cortisol_before_sleep(None)) and np.isnan(mmash.cortisol_before_sleep(sal.iloc[1:]))


def test_hrv_known_rmssd_uses_only_segments_before_bedtime_and_applies_artifact_rules():
    rr = _rr()
    bed = 22 * 3600                                                                              # in bed 22:00 on day 1
    seg = mmash.segment_rmssd(rr, bed)
    assert len(seg) >= 100 and np.allclose(seg["rmssd_ms"], 40.0, atol=1.0)
    assert (seg["segment"] + 1).max() * mmash.SEGMENT_SEC <= bed                                 # nothing at or after bedtime
    h = mmash.daytime_hrv(rr, bed)
    assert h["hrv_rmssd_median"] == pytest.approx(40.0, abs=1.0) and h["n_hrv_segments"] == len(seg)
    # changing everything recorded AFTER bedtime changes nothing
    after = rr.copy()
    secs = after["time"].map(mmash._clock_seconds) + (after["day"] - 1) * 86400
    after.loc[secs >= bed, "ibi_s"] = np.where(np.arange((secs >= bed).sum()) % 2 == 0, 0.5, 1.5)
    assert mmash.daytime_hrv(after, bed) == h
    # invalid intervals and > 20% jumps are not used: all-invalid data gives no segments
    bad = rr.assign(ibi_s=np.where(np.arange(len(rr)) % 2 == 0, 0.1, 2.5))
    assert len(mmash.segment_rmssd(bad, bed)) == 0
    jumpy = rr.assign(ibi_s=np.where(np.arange(len(rr)) % 2 == 0, 0.6, 1.0))                     # +67% jumps, all excluded
    assert len(mmash.segment_rmssd(jumpy, bed)) == 0
    # fewer than 3 valid segments -> missing; no RR at all -> missing
    short = mmash.daytime_hrv(rr, 10 * 3600 + 8 * 60)
    assert np.isnan(short["hrv_rmssd_median"]) and short["n_hrv_segments"] < 3
    assert np.isnan(mmash.daytime_hrv(None, bed)["hrv_rmssd_median"])


def test_build_table_handles_missing_files_values_and_ignores_actigraph(tmp_path):
    _write_user(tmp_path, 1, [(2, "00:46", 165, 144), (2, "03:57", 213, 196)], dsi=23, actigraph_garbage=True)
    _write_user(tmp_path, 2, None, dsi=26)                                                        # no sleep file rows
    _write_user(tmp_path, 3, [(1, "22:29", 443, 400)], dsi=11, stai2=0, with_saliva=False)
    t = mmash.build_table(tmp_path).set_index("user")
    assert list(t.index) == ["user_1", "user_2", "user_3"]                                         # numeric order
    assert t.loc["user_1", "sleep_efficiency"] == pytest.approx(100 * 340 / 378) and t.loc["user_1", "dsi"] == 23
    assert t.loc["user_1", "cortisol_before_sleep"] == 0.05 and np.isfinite(t.loc["user_1", "hrv_rmssd_median"])
    assert np.isnan(t.loc["user_2", "sleep_efficiency"])
    assert np.isnan(t.loc["user_3", "cortisol_before_sleep"]) and np.isnan(t.loc["user_3", "stai_trait"])
    assert not any(c.startswith("panas") or "wake" in c for c in t.columns)                        # nothing from after waking


# ------------------------------------------------------------------------------------------------ statistics
def test_spearman_summary_direction_p_values_bootstrap_and_degenerate_inputs():
    x = np.arange(20.0)
    y = -x + np.random.default_rng(0).normal(0, 2, 20)
    r = mmash.spearman_summary(x, y, n_boot=500)
    assert r["rho"] < -0.8 and r["ci_lo"] < r["rho"] < r["ci_hi"] <= 0
    assert r["p_one_sided_less"] == pytest.approx(r["p_two_sided"] / 2) and r["p_one_sided_less"] < 0.001
    assert r == mmash.spearman_summary(x, y, n_boot=500)                                          # deterministic
    pos = mmash.spearman_summary(x, -y, n_boot=200)
    assert pos["rho"] > 0.8 and pos["p_one_sided_less"] > 0.99                                    # wrong direction: one-sided p ~ 1
    const = mmash.spearman_summary(np.ones(10), np.arange(10.0))
    assert np.isnan(const["rho"]) and const["n"] == 10
    assert mmash.spearman_summary([1, 2, np.nan, 4, 5, 6], [3, 1, 2, np.nan, 6, 5])["n"] == 4      # complete pairs only


def test_minimum_detectable_correlation():
    r22 = mmash.min_detectable_rho(22, 0.05, 0.8, two_sided=False)
    assert 0.50 < r22 < 0.56                                                                       # about 0.52-0.53 for n = 22
    assert mmash.min_detectable_rho(22, two_sided=True) > r22 > mmash.min_detectable_rho(40)
    assert mmash.min_detectable_rho(22, spearman=True) > mmash.min_detectable_rho(22, spearman=False)
    z = 1.6449 + 0.8416
    assert np.arctanh(mmash.min_detectable_rho(22, spearman=False)) == pytest.approx(z / np.sqrt(19), rel=1e-3)
    assert np.isnan(mmash.min_detectable_rho(4))


def _fake_table(n=22, seed=0, effect=0.0):
    rng = np.random.default_rng(seed)
    dsi = rng.uniform(5, 75, n)
    se = 88 + effect * (dsi - 40) / 10 + rng.normal(0, 3, n)
    return pd.DataFrame({"user": [f"user_{i + 1}" for i in range(n)], "sleep_efficiency": se, "dsi": dsi,
                         "stai_state": rng.uniform(25, 55, n), "stai_trait": rng.uniform(25, 55, n),
                         "cortisol_before_sleep": rng.uniform(0.01, 0.1, n), "hrv_rmssd_median": rng.uniform(20, 60, n),
                         "n_sleep_rows": 1, "bed_seconds": 1e5, "minutes_in_bed": 400.0, "n_hrv_segments": 50})


def test_run_e13_family_holm_exclusions_and_verdict():
    t = _fake_table(seed=1, effect=-2.0)
    t.loc[0, "sleep_efficiency"] = np.nan                                                          # a user without a night
    res = mmash.run_e13(t, n_boot=200)
    c = res["correlations"]
    assert list(c["role"]) == ["primary"] + ["secondary"] * 4 and res["n_with_night"] == 21 and (c["n"] <= 21).all()
    sec = c[c["role"] == "secondary"]
    assert set(sec["key"]) == {"stai_state", "stai_trait", "cortisol", "hrv"}
    assert np.allclose(sec["p_holm"], comparison.holm_adjust(sec["p_two_sided"])) and np.isnan(c.iloc[0]["p_holm"])
    assert res["verdict"]["supported"] and c.iloc[0]["rho"] < 0 and c.iloc[0]["p_one_sided_less"] < 0.05
    null = mmash.run_e13(_fake_table(seed=2, effect=0.0), n_boot=200)
    assert not null["verdict"]["supported"] or null["correlations"].iloc[0]["p_one_sided_less"] < 0.05
    positive = mmash.run_e13(_fake_table(seed=3, effect=+3.0), n_boot=100)
    assert not positive["verdict"]["supported"] and "not supported" in positive["verdict"]["sentence"]
    assert res["mdr_n22_one_sided"] == pytest.approx(mmash.min_detectable_rho(22, 0.05, 0.8, False))


def test_summary_is_labelled_exploratory_and_states_the_minimum_detectable_correlation():
    res = mmash.run_e13(_fake_table(seed=4), n_boot=100)
    text = mmash_report.e13_summary(res, "C:/somewhere")
    assert text.startswith("# E13") and "Exploratory, between-person" in text and res["verdict"]["sentence"] in text
    assert "Minimum detectable correlation" in text and f"{res['mdr_n22_one_sided']:.2f}" in text
    assert "not evidence of no association" in text and "wake up" in text                          # states what is NOT used
    assert "Holm" in text
