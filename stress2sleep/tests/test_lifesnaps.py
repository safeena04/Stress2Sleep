"""E14 LifeSnaps replication: data rules, alignment, identical rows, effect, permutation test, power simulation and the bound guard."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import comparison, lifesnaps as L, lifesnaps_power as P, lifesnaps_report as R
from app.evaluation import participant_splits

ROOT = Path(__file__).resolve().parents[1]


def _hourly(rows):
    cols = ["id", "date", "hour", "TENSE/ANXIOUS", "bpm", "steps"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _daily(rows):
    df = pd.DataFrame(rows, columns=["id", "date", "minutesAsleep", "minutesAwake", "sleep_efficiency"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# ------------------------------------------------------------------------------------------------ data rules
def test_dedupe_keeps_the_first_row_and_reports_what_it_found():
    h = _hourly([("a", "2021-05-01", 0, np.nan, 60, 1), ("a", "2021-05-01", 0, np.nan, 60, 1),      # identical duplicate
                 ("a", "2021-05-01", 13, np.nan, 70, 5), ("a", "2021-05-01", 13, np.nan, 99, 5),    # differs in a non-SEMA column
                 ("a", "2021-05-01", 10, 1.0, 80, 9)])
    clean, rep = L.dedupe_hourly(h)
    assert len(clean) == 3 and rep == {"extra_rows_dropped": 2, "duplicated_keys": 2, "keys_identical_in_all_columns": 1,
                                       "keys_with_a_sema_answer": 0}
    assert clean[(clean["hour"] == 13)]["bpm"].iloc[0] == 70                                       # first in file order kept
    assert clean[clean["hour"] == 10]["TENSE/ANXIOUS"].iloc[0] == 1.0


def test_tension_share_uses_only_answers_between_0900_and_2059():
    h = _hourly([("a", "2021-05-01", 8, 1.0, 0, 0), ("a", "2021-05-01", 9, 1.0, 0, 0), ("a", "2021-05-01", 15, 0.0, 0, 0),
                 ("a", "2021-05-01", 20, 0.0, 0, 0), ("a", "2021-05-01", 21, 1.0, 0, 0), ("a", "2021-05-01", 23, 1.0, 0, 0),
                 ("a", "2021-05-01", 12, np.nan, 0, 0),                                                # not an answer
                 ("b", "2021-05-01", 22, 1.0, 0, 0)])                                                   # only a late answer: no value
    t = L.daily_tension(h).set_index(["id", "date"])
    r = t.loc[("a", pd.Timestamp("2021-05-01"))]
    assert r["n_answers"] == 3 and r["share"] == pytest.approx(1 / 3) and r["any"] == 1.0           # hours 9, 15, 20 count; 8, 21, 23 do not
    assert ("b", pd.Timestamp("2021-05-01")) not in t.index
    assert L.SEMA_HOURS == (9, 20)


def test_outcome_definition_and_night_length_window():
    d = _daily([("a", "2021-05-01", 179 - 20, 20, 90), ("a", "2021-05-02", 180 - 20, 20, 90), ("a", "2021-05-03", 960 - 100, 100, 91),
                ("a", "2021-05-04", 961 - 100, 100, 92), ("a", "2021-05-05", 0, 200, 93), ("a", "2021-05-06", 400, 50, 94),
                ("a", "2021-05-07", np.nan, np.nan, np.nan)])
    s = L.outcome_table(d).set_index("date")
    assert list(s["ok"]) == [False, True, True, False, False, True]                                 # 179 no, 180 yes, 960 yes, 961 no, 0 asleep no
    assert s.loc["2021-05-06", "se"] == pytest.approx(100 * 400 / 450) and s.loc["2021-05-06", "fitbit_se"] == 94
    assert np.isnan(s.loc["2021-05-01", "se"]) and np.isnan(s.loc["2021-05-04", "fitbit_se"])


# ------------------------------------------------------------------------------------------------ alignment and leakage
def _panel(shares, ses, pid="a", start="2021-06-01"):
    n = len(shares)
    return pd.DataFrame({"id": pid, "date": pd.date_range(start, periods=n), "share": shares, "any": np.where(np.isnan(shares), np.nan, np.array(shares) > 0),
                         "n_answers": 2.0, "se": ses, "fitbit_se": np.array(ses) + 3.0, "tib": 450.0})


def test_previous_day_alignment_features_and_personal_baseline():
    shares = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0])
    ses = np.array([np.nan, 85, 86, 87, 88, 89, 90, 91, 92, 93.0])
    f = L.features_from_panel(_panel(shares, ses)).reset_index(drop=True)
    r = f.iloc[6]                                                                                   # night of day D = index 6
    assert r["t1"] == shares[5] and r["_o_sum"] == shares[4] + shares[3] and r["_o_n"] == 2          # D-1; D-2, D-3 are the others
    assert r["t3"] == pytest.approx(np.mean(shares[3:6])) and r["_past_mean"] == pytest.approx(np.mean(shares[:5]))
    assert r["tdev"] == pytest.approx(shares[5] - np.mean(shares[:5]))
    assert r["baseline"] == pytest.approx(np.nanmean(ses[:6]))                                      # nights on or before day D-1 only
    assert r["y"] == ses[6] and r["eligible"]
    assert np.isnan(f.iloc[0]["t1"]) and not f.iloc[0]["eligible"] and np.isnan(f.iloc[1]["baseline"])  # day 0 has no outcome / no history


def test_same_day_alignment_uses_day_d_and_is_labelled_as_a_different_input():
    shares = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5])
    ses = np.full(8, 88.0)
    prev = L.features_from_panel(_panel(shares, ses), alignment="previous").iloc[5]
    same = L.features_from_panel(_panel(shares, ses), alignment="same_day").iloc[5]
    assert prev["t1"] == shares[4] and same["t1"] == shares[5]
    assert same["baseline"] == prev["baseline"]                                                     # baseline rule identical
    with pytest.raises(ValueError):
        L.features_from_panel(_panel(shares, ses), alignment="next_day")


def test_features_of_night_d_do_not_change_when_day_d_or_later_changes():
    rng = np.random.default_rng(0)
    shares, ses = rng.uniform(0, 1, 30), rng.normal(88, 3, 30)
    f0 = L.features_from_panel(_panel(shares, ses)).iloc[:20]
    s2, y2 = shares.copy(), ses.copy()
    s2[20:] = rng.uniform(0, 1, 10)                                                                  # change day 20 and everything after it
    y2[20:] = rng.normal(88, 3, 10)
    f1 = L.features_from_panel(_panel(s2, y2)).iloc[:21]
    cols = ["t1", "t3", "tdev", "baseline", "y", "_o_sum", "_o_n", "_past_mean"]
    pd.testing.assert_frame_equal(f0[cols].reset_index(drop=True), f1.iloc[:20][cols].reset_index(drop=True))   # nights 0-19 identical
    s3 = shares.copy()
    s3[10] = 1 - s3[10]
    f3 = L.features_from_panel(_panel(s3, ses))
    assert f3.iloc[10]["t1"] == f0.iloc[10]["t1"]                                                    # day D's own tension is not an input
    assert f3.iloc[11]["t1"] != f0.iloc[11]["t1"]                                                    # but it is the input of the next night


def test_calendar_gaps_are_not_bridged():
    shares = np.array([0.2, np.nan, 0.6, 0.4, 0.8, 0.1])
    f = L.features_from_panel(_panel(shares, np.full(6, 88.0)))
    assert not f.iloc[2]["eligible"] and np.isnan(f.iloc[2]["t1"])                                   # day D-1 has no answers: night not eligible
    assert f.iloc[3]["t1"] == 0.6 and f.iloc[3]["_o_n"] == 1                                          # only D-3 (0.2) available among the others


# ------------------------------------------------------------------------------------------------ selection and identical rows
def _synthetic_study(n_people=8, n_nights=40, beta=0.0, seed=1):
    cal = {"night_counts": np.full(n_people, n_nights), "person_share": np.array([0.1, 0.25, 0.4, 0.6]), "n_answer_probs": {1: 0.3, 2: 0.4, 3: 0.3},
           "share_lag1": 0.2, "share_within_sd": 0.3, "se_mean": 87.0, "se_between_sd": 2.0, "se_within_sd": 3.5, "se_lag1": 0.2, "n_participants": n_people}
    return cal, P.simulate_panel(cal, beta, seed, rho=0.4, kappa=1.0)


def test_selection_steps_report_what_is_lost_at_each_step():
    d = _daily([("a", "2021-05-01", 400, 50, 94), ("a", "2021-05-02", 100, 20, 90), ("b", "2021-05-01", 400, 50, 94), ("b", "2021-05-02", np.nan, np.nan, np.nan)])
    panel = _panel(np.array([0.5, 0.5]), np.array([np.nan, 88.0]), pid="a")
    panel = pd.concat([panel, _panel(np.array([np.nan, 0.5]), np.array([np.nan, np.nan]), pid="b")], ignore_index=True)
    feats = L.features_from_panel(panel)
    st = L.selection_steps(d, panel, feats, min_nights=(1, 2))
    assert list(st["participants"][:3]) == [2, 2, 2] and list(st["nights"][:3]) == [4, 3, 2]       # all rows, sleep records, 180-960 min window
    assert st.loc[3, "nights"] == 1 and st["nights_lost"].iloc[3] == 1                                # only a's second night has a D-1 tension share
    assert "primary" in st.loc[4, "step"] and "sensitivity" in st.loc[5, "step"] and st.loc[5, "participants"] == 0
    assert st.loc[5, "participants_lost"] == 1 and st.loc[5, "nights_lost"] == 1                      # measured against the eligible-nights step, never negative
    assert (st[["participants_lost", "nights_lost"]] >= 0).all().all()


def test_analysis_set_keeps_only_participants_with_enough_eligible_nights():
    _, panel = _synthetic_study(n_people=4, n_nights=25)
    feats = L.features_from_panel(panel)
    drop = feats["participant_id"].iloc[0]
    idx = feats.index[(feats["participant_id"] == drop) & feats["eligible"]]
    feats.loc[idx[4:], "eligible"] = False                                                            # this person keeps only 4 eligible nights
    fr = L.analysis_frame(feats, 20)
    assert drop not in set(fr["participant_id"]) and fr["participant_id"].nunique() == 3
    assert L.analysis_frame(feats, 3)["participant_id"].nunique() == 4 and L.analysis_frame(feats, 5)["participant_id"].nunique() == 3


def test_ridge_random_forest_and_baseline_are_scored_on_identical_rows():
    _, panel = _synthetic_study(n_people=6, n_nights=35, beta=2.0, seed=3)
    feats = L.features_from_panel(panel)
    res = L.run_primary(feats, bound=1.0, n_perm=9, n_boot=50, min_nights=20)
    oof = res["oof"]
    keys = {m: tuple(zip(g["participant_id"], g["date"])) for m, g in oof.groupby("model")}
    assert set(keys) == {"personal_baseline", "ridge", "random_forest"} and len(set(keys.values())) == 1
    ys = {m: tuple(np.round(g["y"], 8)) for m, g in oof.groupby("model")}
    assert len(set(ys.values())) == 1 and oof["pred"].notna().all()
    fr = res["frame"]
    assert len(fr) == len(keys["ridge"]) and (fr["participant_id"].to_numpy() == oof[oof["model"] == "ridge"]["participant_id"].to_numpy()).all()
    c = res["cmp_ridge"]["_mae"]
    assert list(c.index) == sorted(fr["participant_id"].unique()) and c.notna().all().all()
    assert res["cmp_ridge"]["n_nights"] == res["cmp_rf"]["n_nights"] == len(fr)
    assert res["holm"][0] >= res["cmp_rf"]["wilcoxon_p"] and np.allclose(res["holm"], comparison.holm_adjust([res["cmp_rf"]["wilcoxon_p"], res["perm"]["p_one_sided"]]))


# ------------------------------------------------------------------------------------------------ effect, permutation, TOST
def test_effect_is_the_prediction_for_share_0_minus_share_1_and_finds_a_built_in_effect():
    cal, panel = _synthetic_study(n_people=10, n_nights=70, beta=4.0, seed=5)
    fr = L.analysis_frame(L.features_from_panel(panel), 20)
    splits = participant_splits(fr)
    res = L.fit_predict(fr, "ridge", splits)
    assert 1.0 < np.nanmean(res["effect"]) < 6.0                                                    # built-in effect is 4 SE points per share 0 -> 1
    null_cal, null_panel = _synthetic_study(n_people=10, n_nights=70, beta=0.0, seed=5)
    fr0 = L.analysis_frame(L.features_from_panel(null_panel), 20)
    eff0 = np.nanmean(L.fit_predict(fr0, "ridge", participant_splits(fr0))["effect"])
    assert abs(eff0) < 1.5
    # the what-if recomputes t3 and tdev: the effect is not just the t1 coefficient
    t3_0, tdev_0 = L.tension_features(np.zeros(3), np.array([0.5, 1.0, 0.0]), np.array([2.0, 2.0, 0.0]), np.array([0.3, np.nan, 0.2]))
    assert np.allclose(t3_0, [0.5 / 3, 1.0 / 3, 0.0]) and np.isnan(tdev_0[1]) and tdev_0[0] == pytest.approx(-0.3)


def test_shuffling_keeps_each_persons_values_and_recomputes_the_derived_features():
    _, panel = _synthetic_study(n_people=3, n_nights=30, seed=7)
    fr = L.analysis_frame(L.features_from_panel(panel), 5)
    sh = L.shuffled_within_participant(fr, np.random.default_rng(0))
    for pid, g in fr.groupby("participant_id"):
        s = sh[sh["participant_id"] == pid]
        assert sorted(g["t1"]) == pytest.approx(sorted(s["t1"])) and (g["y"].to_numpy() == s["y"].to_numpy()).all()    # outcome untouched
        assert np.allclose(g["baseline"].to_numpy(), s["baseline"].to_numpy(), equal_nan=True)
    assert not np.allclose(fr["t1"], sh["t1"])
    exp3, expd = L.tension_features(sh["t1"], sh["_o_sum"], sh["_o_n"], sh["_past_mean"])
    assert np.allclose(sh["t3"], exp3) and np.allclose(sh["tdev"], expd, equal_nan=True)


def test_permutation_test_is_one_sided_with_the_pre_specified_p_formula():
    _, panel = _synthetic_study(n_people=8, n_nights=60, beta=6.0, seed=9)
    fr = L.analysis_frame(L.features_from_panel(panel), 20)
    splits = participant_splits(fr)
    obs = float(np.nanmean(L.fit_predict(fr, "ridge", splits)["effect"]))
    t = L.permutation_test(fr, splits, obs, n_perm=19, seed=1)
    assert t["n_perm"] == 19 and 1 / 20 <= t["p_one_sided"] <= 1 and t["p_one_sided"] <= 0.1         # strong effect: observed beats (almost) all nulls
    assert L.N_PERM == 199 and P.N_PERM_POWER == 99
    t_null = L.permutation_test(fr, splits, -5.0, n_perm=9, seed=1)                                    # an observed value below every null
    assert t_null["p_one_sided"] == pytest.approx(1.0)
    assert L.permutation_test(fr, splits, 1e9, n_perm=9, seed=1)["p_one_sided"] == pytest.approx(1 / 10)


def test_h1_verdict_rule_and_tost_uses_the_bound_it_is_given():
    a, b = pd.Series([2.0, 2.1, 2.2, 2.0]), pd.Series([2.3, 2.4, 2.5, 2.2])
    assert L.h1_verdict(a, b, 0.03)["supported"] and not L.h1_verdict(a, b, 0.2)["supported"]
    assert not L.h1_verdict(b, a, 0.01)["supported"]                                                 # significant but WORSE than the baseline
    _, panel = _synthetic_study(n_people=8, n_nights=50, beta=0.0, seed=11)
    fr = L.analysis_frame(L.features_from_panel(panel), 20)
    eff = L.fit_predict(fr, "ridge", participant_splits(fr))["effect"]
    wide, narrow = L.effect_tost(fr, eff, 5.0, n_boot=300), L.effect_tost(fr, eff, 0.01, n_boot=300)
    assert wide["equivalent"] and not narrow["equivalent"] and wide["bound"] == 5.0 and narrow["bound"] == 0.01
    assert wide["ci90_lo"] == narrow["ci90_lo"]                                                      # same data, same 90% CI; only the bound differs


# ------------------------------------------------------------------------------------------------ power simulation
def test_simulated_se_differs_between_betas_by_exactly_beta_times_the_previous_share():
    cal, p0 = _synthetic_study(n_people=3, n_nights=40, beta=0.0, seed=21)
    _, p2 = _synthetic_study(n_people=3, n_nights=40, beta=2.0, seed=21)
    assert np.allclose(p0["share"], p2["share"], equal_nan=True)                                     # the same data seed gives the same tension series
    for pid, g0 in p0.groupby("id"):
        g2 = p2[p2["id"] == pid]
        lag = g0["share"].shift(1).to_numpy()
        ok = g0["se"].notna() & (g0["se"] > 41) & (g0["se"] < 99) & g2["se"].notna()
        assert np.allclose((g0["se"] - g2["se"])[ok], 2.0 * lag[ok.to_numpy()], atol=1e-8)
    assert p0.groupby("id").size().tolist() == [43, 43, 43]                                          # observed night counts + 3 days of history


def test_calibration_uses_marginals_and_the_bound_rule_rounds_up():
    _, panel = _synthetic_study(n_people=5, n_nights=50, beta=3.0, seed=31)
    feats = L.features_from_panel(panel)
    cal = P.calibrate(panel, L.analysis_frame(feats, 20))
    assert cal["n_participants"] == 5 and cal["night_counts"].sum() == len(L.analysis_frame(feats, 20))
    assert 0 < cal["se_within_sd"] < 10 and -1 < cal["se_lag1"] < 1 and 0 <= cal["share_within_sd"] <= 1
    table = pd.DataFrame({"beta": [0.0, 1.0, 2.0, 4.0], "power": [0.05, 0.4, 0.7, 0.95]})
    b = P.interpolate_bound(table)
    assert b["beta_exact"] == pytest.approx(2.0 + (0.8 - 0.7) * 2.0 / 0.25) and b["bound"] == pytest.approx(2.8)    # exact 2.8 -> 2.8
    assert P.interpolate_bound(pd.DataFrame({"beta": [0, 1.0], "power": [0.1, 0.3]}))["bound"] is None
    exact = P.interpolate_bound(pd.DataFrame({"beta": [0.0, 1.0], "power": [0.0, 1.0]}))                        # 0.8 reached at beta 0.8
    assert exact["bound"] == pytest.approx(0.8)
    up = P.interpolate_bound(pd.DataFrame({"beta": [0.0, 1.0], "power": [0.0, 0.93]}))                          # 0.8602 -> rounded UP to 0.90
    assert up["beta_exact"] == pytest.approx(0.8 / 0.93) and up["bound"] == pytest.approx(0.90)


def test_power_one_returns_a_valid_study_result_and_summary():
    cal, _ = _synthetic_study(n_people=6, n_nights=40)
    rho, kappa = 0.4, 1.0
    r = P.power_one(cal, 6.0, 0, rho, kappa, n_perm=9)
    assert 0.1 <= r["p_one_sided"] <= 1 and r["detected"] == (r["p_one_sided"] <= 0.05) and r["n_nights"] > 100
    sims = pd.DataFrame([{"beta": 0.0, "sim": i, "observed_effect": 0.1, "p_one_sided": 0.5, "detected": i < 1, "n_nights": 100} for i in range(10)]
                        + [{"beta": 2.0, "sim": i, "observed_effect": 2.0, "p_one_sided": 0.01, "detected": True, "n_nights": 100} for i in range(10)])
    s = P.summarise(sims)
    assert list(s["power"]) == [0.1, 1.0] and (s["ci_lo"] <= s["power"]).all() and (s["power"] <= s["ci_hi"]).all()


# ------------------------------------------------------------------------------------------------ the bound guard and reports
@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_lifesnaps_t", ROOT / "scripts" / "run_lifesnaps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_models_refuse_to_run_without_the_documented_bound(runner, tmp_path, monkeypatch):
    nf = tmp_path / "NEXT_STEPS.md"
    nf.write_text("**E14 TOST bound (SE points, tension share 0 vs 1): NOT YET SET (power simulation not yet run)**")
    assert runner.read_bound_from_next_steps(nf) is None
    nf.write_text("text\n**E14 TOST bound (SE points, tension share 0 vs 1): 2.85**\nmore")
    assert runner.read_bound_from_next_steps(nf) == 2.85
    (tmp_path / "E14_power_bound.json").write_text('{"bound": 2.85}')
    monkeypatch.setattr(runner, "read_bound_from_next_steps", lambda path=None: None)
    with pytest.raises(SystemExit, match="must state the TOST bound"):
        runner.stage_models(tmp_path, tmp_path)
    monkeypatch.setattr(runner, "read_bound_from_next_steps", lambda path=None: 3.0)                 # documented value differs from the simulation
    with pytest.raises(SystemExit, match="must state the TOST bound"):
        runner.stage_models(tmp_path, tmp_path)
    with pytest.raises(SystemExit, match="Run --stage power first"):
        runner.stage_models(tmp_path / "empty", tmp_path)


def test_next_steps_documents_the_approved_rules():
    text = (ROOT / "NEXT_STEPS.md").read_text(encoding="utf-8")
    assert "## E14 (approved): LifeSnaps replication" in text and "E14 (proposed, not approved)" not in text
    for needle in ["09:00-20:59", "180 and 960 minutes", "NOT +-0.5", "first row in file order is kept", "E14 TOST bound (SE points, tension share 0 vs 1):"]:
        assert needle in text, needle


def test_summaries_are_labelled_and_state_the_verdict_and_the_bound():
    cal, panel = _synthetic_study(n_people=6, n_nights=40, beta=3.0, seed=41)
    feats = L.features_from_panel(panel)
    res = L.run_primary(feats, bound=2.5, n_perm=9, n_boot=50)
    steps = L.selection_steps(_daily([("s00", "2021-01-01", 400, 50, 90)]), panel, feats)
    sens = pd.DataFrame([{"analysis": "x", "participants": 6, "nights": 100, "diff vs baseline": 0.0, "95% CI": "-", "Wilcoxon p": 0.5, "effect": 0.1,
                          "90% CI lo": -0.1, "90% CI hi": 0.3, "equivalent": True}])
    text = R.e14_summary(res, steps, {"extra_rows_dropped": 70, "duplicated_keys": 70, "keys_identical_in_all_columns": 69, "keys_with_a_sema_answer": 0}, sens, 2.5)
    assert text.startswith("# E14") and res["verdict"]["sentence"] in text and "2.50" in text and "TOST" in text
    assert "participants and nights lost" in text and "De-duplication" in text and "Limitations" in text
    ptext = R.power_summary({"power": pd.DataFrame({"beta": [0.0, 2.0], "n_sims": [40, 40], "n_detected": [2, 36], "power": [0.05, 0.9], "ci_lo": [0.01, 0.77],
                                                    "ci_hi": [0.17, 0.96], "mean_observed_effect": [0.0, 1.9]}),
                             "bound": {"beta_exact": 1.5, "bound": 1.5}, "rho": 0.4, "kappa": 1.0, "n_perm": 99, "n_sims": 40}, cal)
    assert "TOST bound = 1.50" in ptext and "marginals only" in ptext
