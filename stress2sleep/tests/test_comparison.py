import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from app import comparison
from app.data.synthetic import SCMConfig, generate
from app.evaluation import participant_cv
from app.features import build_features, labelled

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_experiments():
    spec = importlib.util.spec_from_file_location("run_experiments_under_test", ROOT / "scripts" / "run_experiments.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- statistics helpers
def test_holm_adjust_known_values():
    adj = comparison.holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])           # step-down with monotone enforcement
    assert (comparison.holm_adjust([0.5, 0.9]) <= 1.0).all()


def test_wilcoxon_identical_samples_gives_p_one():
    assert comparison.wilcoxon_p([1, 2, 3], [1, 2, 3]) == 1.0


def test_per_participant_mae():
    d = pd.DataFrame({"participant_id": ["a", "a", "b"], "se_next": [90.0, 80.0, 70.0]})
    out = comparison.per_participant_mae(d, [88.0, 84.0, 70.0])
    assert out["a"] == 3.0 and out["b"] == 0.0


def test_friedman_mean_rank_orders_models():
    rng = np.random.default_rng(0)
    base = rng.normal(2, 0.3, size=20)
    mae = pd.DataFrame({"good": base, "mid": base + 0.5, "bad": base + 1.0})
    fr = comparison.friedman_test(mae)
    assert fr["p_value"] < 0.001
    assert fr["mean_rank"]["good"] == 1.0 and fr["mean_rank"]["bad"] == 3.0


def test_bootstrap_ci_is_reproducible_and_brackets_a_clear_difference():
    rng = np.random.default_rng(1)
    base = rng.normal(2, 0.3, size=16)
    mae = pd.DataFrame({"ref": base, "better": base - 0.2 + rng.normal(0, 0.02, 16)})
    a = comparison.bootstrap_diff_ci(mae, "ref", n_boot=500, seed=3)
    b = comparison.bootstrap_diff_ci(mae, "ref", n_boot=500, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert a["ci_hi"].iloc[0] < 0                          # model is clearly better than the reference


def _mae_frame(n=24, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(2.0, 0.3, size=n)
    noise = lambda: rng.normal(0, 0.02, n)  # noqa: E731
    return pd.DataFrame({"personal_baseline": base + 0.3 + noise(), "ridge": base + 0.3 + noise(),
                         "mlp": base + 0.6 + noise(), "ensemble": base + noise()})


def test_verdict_names_a_best_model_only_when_it_beats_all_others():
    mae = _mae_frame()
    v = comparison.verdict("ensemble", comparison.pairwise_vs(mae, "ensemble"))
    assert v["best_is_clear"] and v["sentence"] == "Best model = ensemble."


def test_verdict_reports_tie_and_prefers_simplest():
    mae = _mae_frame()
    mae["ridge"] = mae["ensemble"] + np.random.default_rng(5).normal(0, 0.05, len(mae))  # ridge ~ ensemble
    v = comparison.verdict("ensemble", comparison.pairwise_vs(mae, "ensemble"))
    assert not v["best_is_clear"]
    assert "ridge" in v["tied"] and "mlp" not in v["tied"]
    assert v["sentence"] == ("No model is significantly better than ensemble; "
                             "the simplest of the tied models is ridge.")


# ---------------------------------------------------------------- shared folds
def test_participant_cv_accepts_prebuilt_splits_and_matches_default():
    f = labelled(build_features(generate(SCMConfig(n_participants=5, n_days=60, seed=2))))
    splits = list(GroupKFold(n_splits=5).split(f, groups=f["participant_id"].to_numpy()))
    a = participant_cv(f, {"kind": "ridge"}, calibrate=False)
    b = participant_cv(f, {"kind": "ridge"}, calibrate=False, splits=splits)
    assert np.allclose(a["pred"], b["pred"]) and b["metrics"]["n_folds"] == 5


# ---------------------------------------------------------------- E6 runner
def test_ensemble_coverage_flag(run_experiments):
    low = run_experiments.ensemble_calibration_note(pd.Series([0.85, 0.87, 0.86]))
    ok = run_experiments.ensemble_calibration_note(pd.Series([0.90, 0.91, 0.89]))
    edge = run_experiments.ensemble_calibration_note(pd.Series([0.88]))   # exactly at the floor: no flag
    one_run_low = run_experiments.ensemble_calibration_note(pd.Series([0.95, 0.95, 0.80]))
    for note in (low, ok, edge, one_run_low):
        assert "Ensemble calibration shortcut" in note                     # limitation is always stated
    assert "FLAG" in low and "FLAG" in one_run_low
    assert "FLAG" not in ok and "FLAG" not in edge


def test_e6_end_to_end_small(run_experiments):
    f = labelled(build_features(generate(SCMConfig(n_participants=5, n_days=70, seed=7))))
    models = [("personal_baseline", "personal_baseline"), ("last_night", "last_night"), ("ridge", "ridge"),
              ("mixed_effects", "mixed_effects"), ("mixed_effects_anchored", "mixed_effects_anchored"),
              ("ensemble", "ensemble")]
    tables, text, info = run_experiments.e6({7: f}, source="synthetic", models=models)
    assert {"E6_model_comparison", "E6_per_participant_mae", "E6_pairwise_tests", "E6_ensemble_weights",
            "E6_mixed_effects_slopes"} <= set(tables)
    comp = tables["E6_model_comparison"]
    assert list(comp["model"]) == [m for m, _ in models]
    for col in ["mae_mean", "r2_mean", "fold_r2_mean_mean", "auroc_poor_mean", "coverage90_mean",
                "interval_width_mean", "monotonicity_violation_rate_mean", "est_gain_minus1_mean",
                "runtime_sec_mean", "mean_rank", "post_hoc"]:
        assert col in comp
    assert len(tables["E6_per_participant_mae"]) == 5                      # one row per held-out person
    w = tables["E6_ensemble_weights"]
    members = ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]
    assert len(w) == 5 and (w[members] >= 0).all().all() and np.allclose(w[members].sum(axis=1), 1.0)
    assert "mixed_effects_anchored" not in w.columns                       # the ensemble keeps its original five
    sl = tables["E6_mixed_effects_slopes"]
    assert {"slope_sd_per_stress_level", "intercept_slope_corr", "re_structure", "baseline_coef"} <= set(sl.columns)
    assert set(sl["model"]) == {"mixed_effects", "mixed_effects_anchored"} and len(sl) == 10
    assert sl[sl["model"] == "mixed_effects_anchored"]["post_hoc"].all()
    # post-hoc model: flagged, outside the pre-specified rank / Friedman / verdict families
    assert comp.set_index("model").loc["mixed_effects_anchored", "post_hoc"]
    assert comp.set_index("model")["mean_rank"].isna()["mixed_effects_anchored"]
    assert info["best_mae_model"] != "mixed_effects_anchored" and info["post_hoc_models"] == ["mixed_effects_anchored"]
    pw = tables["E6_pairwise_tests"]
    pre = pw[pw["family"].str.startswith("pre-specified")]
    assert "mixed_effects_anchored" not in set(pre["model"]) | set(pre["reference"])
    ph = pw[pw["family"] == "post-hoc (exploratory)"]
    assert set(ph["model"]) == {"mixed_effects_anchored"} and set(ph["reference"]) == {"personal_baseline", "mixed_effects"}
    assert (ph["p_holm"] >= ph["wilcoxon_p"] - 1e-12).all() and ph[["ci_lo", "ci_hi"]].notna().all().all()
    base_rows = pre[pre["reference"] == "personal_baseline"]
    assert base_rows[["ci_lo", "ci_hi"]].notna().all().all()
    # summary text
    assert text.startswith("# E6") and "## Verdict" in text and "Ensemble calibration shortcut" in text
    assert ("Best model = " in text) or ("No model is significantly better than" in text)
    assert "## mixed_effects: why a new person can get a poor prediction" in text
    assert "ignores the baseline" in text and "reported as specified" in text
    assert "## Post-hoc variant: mixed_effects_anchored (exploratory)" in text and "(post-hoc)" in text
    assert "not by its score" in text and "Leave-one-participant-out" in text


def test_main_writes_e6_meta_to_separate_file_and_leaves_meta_json_alone(run_experiments, tmp_path, monkeypatch):
    out = tmp_path / "synthetic"
    out.mkdir()
    (out / "meta.json").write_text('{"keep": "me"}')
    (out / "meta_E6_E7.json").write_text('{"E7": {"earlier": true}}')
    monkeypatch.setattr(run_experiments.config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_experiments, "feats_of", lambda cfg: pd.DataFrame())
    stub = ({"E6_model_comparison": pd.DataFrame({"model": ["x"]})}, "# E6 stub\n", {"verdict": "stub"})
    monkeypatch.setattr(run_experiments, "e6", lambda *a, **k: stub)
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--only", "E6"])
    run_experiments.main()
    assert json.loads((out / "meta.json").read_text()) == {"keep": "me"}   # untouched by a partial run
    meta = json.loads((out / "meta_E6_E7.json").read_text())
    assert meta["E6"]["verdict"] == "stub" and meta["E7"] == {"earlier": True}   # merged, not overwritten
    assert (out / "E6_model_comparison.csv").exists() and (out / "E6_summary.md").exists()


# ---------------------------------------------------------------- E7 (weighting study)
def test_shrink_k_parameter_overrides_config_default():
    from app import config
    from app.modeling import S2SModel
    f = labelled(build_features(generate(SCMConfig(n_participants=5, n_days=60, seed=3))))
    a = S2SModel(kind="personal_baseline_shrunk", shrink_k=3.0).fit(f, calibrate=False)
    b = S2SModel(kind="personal_baseline_shrunk").fit(f, calibrate=False)
    n = f["se_n_past"].to_numpy()
    person = np.where(n > 0, f["se_baseline"].fillna(0.0).to_numpy(), 0.0)
    assert np.allclose(a.predict(f), (n * person + 3.0 * a.train_mean) / (n + 3.0))
    assert np.allclose(b.predict(f), (n * person + config.SHRINK_K * b.train_mean) / (n + config.SHRINK_K))
    assert not np.allclose(a.predict(f), b.predict(f))


def test_e7_configs_split_pre_declared_from_sensitivity(run_experiments):
    from app import config
    cfgs = run_experiments.e7_configs()
    by_tier = {t: [c["config"] for c in cfgs if c["tier"] == t] for t in ("reference", "main", "sensitivity")}
    assert by_tier["reference"] == ["default"]
    assert set(by_tier["main"]) == {f"ewm_H{config.BASELINE_HALFLIFE_DAYS:g}", f"shrunk_k{config.SHRINK_K:g}",
                                    "balanced", "poor_nights_lambda1", "poor_nights_lambda2"}
    assert set(by_tier["sensitivity"]) == {"ewm_H3", "ewm_H14", "ewm_H30", "shrunk_k3", "shrunk_k14"}
    names = [c["config"] for c in cfgs]
    assert len(names) == len(set(names))                                  # the main H / k are not repeated in the grid


def test_best_learner_ignores_baselines(run_experiments):
    comp = pd.DataFrame({"model": ["personal_baseline", "last_night", "ridge", "random_forest", "ensemble"],
                         "mae_mean": [2.0, 2.8, 2.2, 2.1, 2.15]})
    assert run_experiments.best_learner(comp) == "random_forest"


def test_e7_end_to_end_small(run_experiments):
    daily = generate(SCMConfig(n_participants=5, n_days=70, seed=9))
    tables, text, info = run_experiments.e7({9: daily}, best_model="mixed_effects", source="synthetic",
                                            h_grid=[3, 7], k_grid=[7], lambdas=[1])
    t = tables["E7_weights"]
    assert set(t["model"]) == {"ridge", "hgb_monotone", "mixed_effects"}
    ridge = t[t["model"] == "ridge"].set_index("config")
    assert set(ridge.index) == {"default", "ewm_H7", "shrunk_k7", "balanced", "poor_nights_lambda1", "ewm_H3"}
    assert ridge.loc["default", ["mae_diff_vs_default", "p_holm"]].isna().all()       # reference row
    assert ridge.loc["default", "mae_verdict"] == "reference"
    others = ridge.drop(index="default")
    assert (others["p_holm"] >= others["wilcoxon_p"] - 1e-12).all()                  # Holm never lowers p
    assert (others["ci_lo"] <= others["ci_hi"]).all()
    assert ridge.loc["ewm_H3", "tier"] == "sensitivity" and ridge.loc["ewm_H7", "tier"] == "main"
    # the reference row equals an independent unweighted run on the same folds
    f = labelled(build_features(daily))
    ref = participant_cv(f, {"kind": "ridge", "feature_set": "stress_baseline"}, calibrate=False)["metrics"]["mae"]
    assert np.isclose(ridge.loc["default", "mae"], ref)
    # mixed effects: weights are not applied, so those settings are skipped and said so
    mixed = set(t[t["model"] == "mixed_effects"]["config"])
    assert "balanced" not in mixed and "poor_nights_lambda1" not in mixed and "ewm_H7" in mixed
    assert "not applied to `mixed_effects`" in text
    # no grid winner is picked and the sensitivity tier is labelled as such
    assert "No setting was chosen as a grid winner" in text and "## Sensitivity grid" in text
    assert "Main result (pre-declared settings)" in text and info["calibrate"] is False


def test_main_runs_e7_with_best_learner_from_this_runs_e6(run_experiments, tmp_path, monkeypatch):
    (tmp_path / "synthetic").mkdir()
    monkeypatch.setattr(run_experiments.config, "RESULTS_DIR", tmp_path)
    comp = pd.DataFrame({"model": ["personal_baseline", "ridge", "random_forest"], "mae_mean": [2.0, 2.3, 2.1]})
    monkeypatch.setattr(run_experiments, "e6", lambda *a, **k: ({"E6_model_comparison": comp}, "# E6\n", {"v": 1}))
    seen = {}

    def fake_e7(daily_by_seed, best, source="synthetic", **k):
        seen["best"], seen["seeds"] = best, list(daily_by_seed)
        return {"E7_weights": pd.DataFrame({"model": [best]})}, "# E7\n", {"best_e6_learner": best}

    monkeypatch.setattr(run_experiments, "e7", fake_e7)
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--only", "E6", "E7"])
    run_experiments.main()
    assert seen == {"best": "random_forest", "seeds": [42, 43, 44]}
    meta = json.loads((tmp_path / "synthetic" / "meta_E6_E7.json").read_text())
    assert {"E6", "E7"} <= set(meta) and not (tmp_path / "synthetic" / "meta.json").exists()
    assert (tmp_path / "synthetic" / "E7_weights.csv").exists() and (tmp_path / "synthetic" / "E7_summary.md").exists()


def test_main_e7_alone_reads_saved_e6_and_stops_clearly_when_missing(run_experiments, tmp_path, monkeypatch):
    out = tmp_path / "synthetic"
    out.mkdir()
    monkeypatch.setattr(run_experiments.config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--only", "E7"])
    with pytest.raises(SystemExit, match="run E6 first"):
        run_experiments.main()
    pd.DataFrame({"model": ["ridge", "mlp"], "mae_mean": [2.3, 2.2]}).to_csv(out / "E6_model_comparison.csv", index=False)
    seen = {}
    monkeypatch.setattr(run_experiments, "e7", lambda d, best, **k: (seen.update(best=best) or
                        ({"E7_weights": pd.DataFrame({"model": [best]})}, "# E7\n", {})))
    run_experiments.main()
    assert seen["best"] == "mlp"


# ---------------------------------------------------------------- leave-one-participant-out protocol
def test_participant_cv_is_leave_one_participant_out_by_default():
    from app.evaluation import participant_splits
    f = labelled(build_features(generate(SCMConfig(n_participants=12, n_days=40, seed=4))))
    splits = participant_splits(f)
    assert len(splits) == 12                                                   # one fold per person, not 10
    assert all(f.iloc[te]["participant_id"].nunique() == 1 for _, te in splits)
    assert all(set(f.iloc[tr]["participant_id"]).isdisjoint(f.iloc[te]["participant_id"]) for tr, te in splits)
    assert len(participant_splits(f, max_folds=8)) == 8                        # an explicit cap still works
    res = participant_cv(f, {"kind": "personal_baseline"}, calibrate=False)["metrics"]
    assert res["n_folds"] == 12
    assert participant_cv(f, {"kind": "personal_baseline"}, calibrate=False, max_folds=8)["metrics"]["n_folds"] == 8


def test_permutation_test_and_runners_default_to_loso_and_e3_keeps_its_cap(run_experiments, monkeypatch):
    import inspect
    from app.evaluation import stress_permutation_test
    assert inspect.signature(stress_permutation_test).parameters["max_folds"].default is None
    calls = []

    def fake_cv(data, kw, **k):
        calls.append(k.get("max_folds"))
        return {"metrics": {"r2": 0.0, "mae": 1.0, "effect_abs_error": 0.0, "est_gain_minus1": 0.0,
                            "true_gain_minus1": 0.0}}

    monkeypatch.setattr(run_experiments, "participant_cv", fake_cv)
    monkeypatch.setattr(run_experiments, "feats_of", lambda cfg: pd.DataFrame())
    run_experiments.e3()
    assert calls and set(calls) == {8}                                         # E3 sweep: explicit 8-fold cap
