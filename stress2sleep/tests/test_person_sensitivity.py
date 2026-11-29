"""Tests for E8 (person-specific stress sensitivity, exploratory follow-up)."""
import numpy as np
import pandas as pd
import pytest

from app import person_sensitivity as ps
from app.data.synthetic import SCMConfig, generate


def test_bh_adjust_known_values_and_properties():
    adj = ps.bh_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.02, 0.04, 0.04, 0.02])
    p = np.array([0.2, 0.9, 0.001, 0.5, 0.04])
    q = ps.bh_adjust(p)
    assert (q >= p - 1e-12).all() and (q <= 1).all()
    assert (np.argsort(p) == np.argsort(q, kind="stable")).all() or np.all(np.diff(q[np.argsort(p)]) >= -1e-12)
    assert ps.bh_adjust([1.0, 1.0]).tolist() == [1.0, 1.0]


def test_ols_slope_recovers_known_slope_and_flags_constant_stress():
    rng = np.random.default_rng(0)
    x = rng.integers(1, 6, 200).astype(float)
    y = 90 - 0.8 * x + rng.normal(0, 0.5, 200)
    r = ps.ols_slope(x, y)
    assert r["slope"] == pytest.approx(-0.8, abs=0.05) and r["se"] > 0
    flat = ps.ols_slope(np.full(50, 3.0), rng.normal(size=50))
    assert np.isnan(flat["slope"]) and np.isnan(flat["se"])


def test_shuffle_p_detects_a_real_slope_and_respects_bounds():
    rng = np.random.default_rng(1)
    x = rng.integers(1, 6, 120).astype(float)
    y = 90 - 1.0 * x + rng.normal(0, 1.0, 120)
    p = ps.shuffle_p(x, y, n_perm=2000, seed=3)
    assert 1 / 2001 <= p < 0.01
    null = ps.shuffle_p(x, rng.normal(0, 1, 120), n_perm=2000, seed=3)
    assert 0.0 < null <= 1.0 and null > 0.01
    assert ps.shuffle_p(np.full(30, 2.0), rng.normal(size=30)) == 1.0       # constant stress: no test possible
    assert ps.shuffle_p(x, y, n_perm=500, seed=9) == ps.shuffle_p(x, y, n_perm=500, seed=9)   # deterministic


def test_circular_shift_p_is_valid_when_both_series_drift_but_plain_shuffle_is_not():
    rng = np.random.default_rng(2)
    shuffle_hits = circ_hits = 0
    reps = 60
    for _ in range(reps):
        n = 100
        x = np.zeros(n)
        y = np.zeros(n)
        for t in range(1, n):                                   # two INDEPENDENT, strongly autocorrelated series
            x[t] = 0.95 * x[t - 1] + rng.normal()
            y[t] = 0.95 * y[t - 1] + rng.normal()
        shuffle_hits += ps.shuffle_p(x, y, n_perm=300, seed=0) < 0.05
        circ_hits += ps.circular_shift_p(x, y) < 0.05
    assert shuffle_hits / reps > 0.25                           # the plain shuffle is badly anti-conservative here
    assert circ_hits / reps < 0.2 and circ_hits < shuffle_hits   # the circular shift stays much closer to 5%


def test_circular_shift_handles_gaps_and_flat_series():
    s = np.array([1, 2, np.nan, 3, 4, 2, np.nan, 5, 3, 2, 1, 4, 5, 3, 2, 1, 2, 3, 4, 5], float)
    y = 90 - s + np.random.default_rng(0).normal(0, 0.1, len(s))
    assert 0.0 < ps.circular_shift_p(s, y) <= 1.0
    assert ps.circular_shift_p(np.full(20, 3.0), np.arange(20.0)) == 1.0


def test_stress_variation_summary():
    v = ps.stress_variation([3, 3, 3, 3, 4, np.nan])
    assert v["stress_n_levels"] == 2 and v["stress_modal_share"] == pytest.approx(0.8)
    assert v["stress_mean"] == pytest.approx(3.2) and v["stress_min"] == 3 and v["stress_max"] == 4
    c = ps.stress_variation([2, 2, 2])
    assert c["stress_sd"] == 0.0 and c["stress_n_levels"] == 1 and c["stress_modal_share"] == 1.0


def _daily_with_constant_person(effect_scale):
    d = generate(SCMConfig(n_participants=7, n_days=110, seed=21, effect_scale=effect_scale))
    flat = d["participant_id"] == d["participant_id"].unique()[0]
    d.loc[flat, "stress"] = np.where(d.loc[flat, "stress"].notna(), 3.0, np.nan)    # one person with constant stress
    return d


def test_end_to_end_strong_effect_is_found_and_constant_person_cannot_show_one():
    res = ps.run_person_sensitivity(_daily_with_constant_person(4.0), n_perm=2000)
    t = res["table"].set_index("participant_id")
    flat = t.iloc[0]
    assert flat["stress_sd"] == 0.0 and flat["low_variation"] and np.isnan(flat["slope"])
    assert flat["p_shuffle"] == 1.0 and not flat["significant"] and flat["direction"] == "n/a"
    others = t.iloc[1:]
    assert (others["slope"] < 0).all() and others["significant"].sum() >= 4          # most people show the built-in effect
    assert (others.loc[others["significant"], "direction"].str.startswith("negative")).all()
    assert (t["q_bh"] >= t["p_shuffle"] - 1e-12).all()
    assert t["min_detectable_slope_80pct"].iloc[1:].notna().all()
    assert set(["stress_sd", "stress_n_levels", "stress_modal_share", "low_variation"]) <= set(t.columns)


def test_end_to_end_null_has_few_discoveries_after_bh():
    res = ps.run_person_sensitivity(generate(SCMConfig(n_participants=8, n_days=110, seed=22, effect_scale=0.0)),
                                    n_perm=2000)
    t = res["table"]
    assert t["significant"].sum() <= 1 and t["significant_circular"].sum() <= 1
    assert len(t) == 8 and t["lmm_blup_slope"].notna().all()


def test_heterogeneity_dersimonian_laird():
    same = pd.DataFrame({"slope": [-0.5, -0.4, -0.6, -0.5, -0.45], "se_slope": [0.5] * 5})
    h = ps.heterogeneity(same)
    assert h["tau"] == 0.0 and h["q_p"] > 0.9
    spread = pd.DataFrame({"slope": [-3.0, -1.0, 0.0, 1.0, 3.0], "se_slope": [0.2] * 5})
    h2 = ps.heterogeneity(spread)
    assert h2["tau"] > 1.5 and h2["q_p"] < 0.001


def test_mixed_model_slopes_picks_best_likelihood_and_returns_person_slopes():
    d = generate(SCMConfig(n_participants=6, n_days=100, seed=23, effect_scale=3.0))
    from app.followups import build_direction_frame
    data = build_direction_frame(d).dropna(subset=["stress", "se_next"])
    mm = ps.mixed_model_slopes(data)
    assert mm["structure"] in {"slope", "intercept"} and mm["fixed_slope"] < 0
    assert set(mm["blup"]) == set(data["participant_id"]) and np.isfinite(mm["llf"])


def test_summary_is_labelled_reports_stress_variation_and_bh():
    res = ps.run_person_sensitivity(_daily_with_constant_person(2.0), n_perm=500)
    text = ps.e8_summary(res)
    assert text.startswith("# E8") and "Exploratory follow-up" in text
    assert "How much does each person's stress vary?" in text and "low stress variation" in text
    assert "Benjamini-Hochberg" in text and "Significant after BH (shuffle test)" in text
    assert "Comparison with the mixed model's random slopes" in text
    assert "not causal effects" in text or "not a causal effect" in text
