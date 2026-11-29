"""Post-hoc refit cluster bootstrap: no person in both training and test, copies held out together, estimate = the ordinary LOSO estimate."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from app import lifesnaps as L, lifesnaps_power as P, refit_bootstrap as RB
from app.data.synthetic import SCMConfig, generate
from app.evaluation import participant_cv, participant_splits
from app.features import build_features, labelled


def _units(n=6, rows=5):
    df = pd.concat([pd.DataFrame({"participant_id": f"p{i}", "x": np.arange(rows) + 10 * i}) for i in range(n)], ignore_index=True)
    return RB.split_units(df)


def test_every_copy_of_a_drawn_person_is_held_out_together_and_never_trains_the_fold():
    units = _units(8, 4)
    rec = []
    seen = {}

    def stub(train, test):
        seen.setdefault(test["participant_id"].iloc[0], []).append(set(train["participant_id"]))
        return np.zeros(len(test))

    # find a seed whose draw contains a duplicated participant
    seed = next(s for s in range(200) if max(Counter(np.random.default_rng(s).choice(8, size=8, replace=True)).values()) >= 2)
    RB.one_resample(units, stub, seed, record=rec)
    draws = Counter(f"p{i}" for i in np.random.default_rng(seed).choice(8, size=8, replace=True))
    assert max(draws.values()) >= 2
    assert len(rec) == len(draws) and {r["held_out"] for r in rec} == set(draws)                 # one fold per UNIQUE drawn person
    assert sum(r["copies_held_out"] for r in rec) == 8
    for r in rec:
        assert r["held_out"] not in r["train_ids"]                                              # the held-out person (any copy) is never in training
        assert r["train_ids"] == set(draws) - {r["held_out"]}                                    # everyone else is
        assert r["train_rows"] == r["expected_train_rows"]                                       # training keeps the other people's multiplicities


def test_pooled_statistic_weights_each_person_by_copies_and_rows():
    units = _units(7, 3)
    for k in list(units):
        units[k]["w"] = float(k[1:]) + 1.0

    def stub(train, test):                                                                         # effect = constant per person; NaN for the first row
        e = np.full(len(test), test["w"].iloc[0])
        e[0] = np.nan
        return e

    for seed in (1, 2, 3):
        draws = Counter(f"p{i}" for i in np.random.default_rng(seed).choice(7, size=7, replace=True))
        expected = sum(m * 2 * (int(k[1:]) + 1.0) for k, m in draws.items()) / sum(m * 2 for k, m in draws.items())
        assert RB.one_resample(units, stub, seed) == pytest.approx(expected)


def test_original_sample_estimate_equals_the_ordinary_loso_estimate_for_e12_and_e14():
    f = labelled(build_features(generate(SCMConfig(n_participants=6, n_days=70, seed=3, effect_scale=1.5))))
    est = RB.pooled_effect_original(RB.split_units(f), RB.fit_effect_e12)
    assert est == pytest.approx(participant_cv(f, {"kind": "ridge"}, calibrate=False)["metrics"]["est_gain_minus1"], abs=1e-9)
    cal = {"night_counts": np.full(6, 40), "person_share": np.array([0.1, 0.25, 0.4, 0.6]), "n_answer_probs": {1: 0.3, 2: 0.4, 3: 0.3}, "share_lag1": 0.2,
           "share_within_sd": 0.3, "se_mean": 87.0, "se_between_sd": 2.0, "se_within_sd": 3.5, "se_lag1": 0.2, "n_participants": 6}
    fr = L.analysis_frame(L.features_from_panel(P.simulate_panel(cal, 3.0, 5, 0.4, 1.0)), 5)
    est14 = RB.pooled_effect_original(RB.split_units(fr), RB.fit_effect_e14)
    assert est14 == pytest.approx(float(np.nanmean(L.fit_predict(fr, "ridge", participant_splits(fr))["effect"])), abs=1e-9)
    # the fold helper is the same arithmetic as the pre-specified fit_predict
    k = fr["participant_id"].iloc[0]
    tr, te = fr[fr["participant_id"] != k], fr[fr["participant_id"] == k]
    res = L.fit_predict(fr, "ridge", [(np.flatnonzero((fr["participant_id"] != k).to_numpy()), np.flatnonzero((fr["participant_id"] == k).to_numpy()))])
    assert np.allclose(L.fold_effect(tr, te), res["effect"][fr["participant_id"] == k])


def test_bootstrap_is_deterministic_independent_of_n_jobs_and_resamples_differ():
    units = _units(6, 4)

    def stub(train, test):
        return test["x"].to_numpy(float)

    a = RB.refit_bootstrap(units, stub, n_boot=12, seed=7, n_jobs=1)
    b = RB.refit_bootstrap(units, stub, n_boot=12, seed=7, n_jobs=2)
    assert np.array_equal(a, b) and len(np.unique(a)) > 3
    assert not np.array_equal(a, RB.refit_bootstrap(units, stub, n_boot=12, seed=8, n_jobs=1))


def test_summary_ci_inside_flag_and_one_sided_p_values():
    boot = np.linspace(-0.2, 0.2, 400)
    s = RB.summarise(boot, 0.0, bound=0.5)
    assert s["inside_bounds"] and s["ci90_lo"] == pytest.approx(np.percentile(boot, 5)) and s["ci90_hi"] == pytest.approx(np.percentile(boot, 95))
    assert s["p_lower"] == pytest.approx(1 / 401) and s["p_tost"] == max(s["p_lower"], s["p_upper"]) and s["n_boot"] == 400
    wide = RB.summarise(np.linspace(-1, 1, 400), 0.0, bound=0.5)
    assert not wide["inside_bounds"] and wide["p_tost"] > 0.05


def test_refit_interval_is_wider_than_the_fixed_model_interval_on_data_with_real_between_person_differences():
    from app.timing_audit import cluster_bootstrap_mean
    f = labelled(build_features(generate(SCMConfig(n_participants=8, n_days=60, seed=11, effect_scale=1.0))))
    units = RB.split_units(f)
    boot = RB.refit_bootstrap(units, RB.fit_effect_e12, n_boot=40, seed=1, n_jobs=1)
    cv = participant_cv(f, {"kind": "ridge"}, calibrate=False)
    vals = np.where((f["stress"].to_numpy() >= 2) & ~np.isnan(cv["gain"]), cv["gain"], np.nan)
    fixed = cluster_bootstrap_mean(vals, f["participant_id"].to_numpy(), 400, 1)
    assert boot.std() > fixed.std()                                                                 # re-fitting adds the model-fitting variability
    assert np.isfinite(boot).all()


def test_post_hoc_label_and_output_location():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_refit_t", root / "scripts" / "run_refit_bootstrap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.OUT.name == "posthoc_refit_bootstrap" and mod.LABEL.startswith("POST-HOC")
    text = mod.summary_text([{"analysis": "E12", "n_participants": 16, "n_nights": 1400, "estimate": -0.017, "fixed_model_estimate": -0.017, "fixed_model_ci90_lo": -0.07,
                              "fixed_model_ci90_hi": 0.05, "ci90_lo": -0.2, "ci90_hi": 0.2, "boot_mean": 0.0, "boot_sd": 0.12, "bound": 0.5, "inside_bounds": True,
                              "p_lower": 0.002, "p_upper": 0.002, "p_tost": 0.002, "perm_n": 199, "perm_null_sd": 0.1, "perm_ci_lo": -0.18, "perm_ci_hi": 0.15,
                              "perm_inside_bounds": True}])
    assert "Post-hoc, not pre-specified" in text and "all copies of a participant" in text and "lies inside +-0.50" in text
