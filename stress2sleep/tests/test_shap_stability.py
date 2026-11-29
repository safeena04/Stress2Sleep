"""SHAP stability across folds: held-out-only explanations, additivity, Kendall's W and the top-3 counts."""
import numpy as np
import pandas as pd
import pytest

from app import lifesnaps as L, lifesnaps_power as P, shap_stability as S
from app.data.synthetic import SCMConfig, generate
from app.evaluation import participant_splits
from app.features import FEATURE_SETS, build_features, labelled


def test_kendalls_w_known_values_including_ties():
    perfect = S.kendalls_w(np.array([[4.0, 3, 2, 1]] * 5))
    assert perfect["W"] == pytest.approx(1.0) and perfect["p_value"] < 0.05 and perfect["n_folds"] == 5 and perfect["n_features"] == 4
    opposed = S.kendalls_w(np.array([[4.0, 3, 2, 1], [1.0, 2, 3, 4]]))
    assert opposed["W"] == pytest.approx(0.0)
    # worked example with a tie: ranks (descending) [1, 2.5, 2.5] and [1, 2, 3] -> S = 6.5, T = 6, W = 78 / 84
    ties = S.kendalls_w(np.array([[3.0, 2, 2], [3.0, 2, 1]]))
    assert ties["W"] == pytest.approx(78 / 84)
    assert np.isnan(S.kendalls_w(np.array([[1.0, 1, 1], [2.0, 2, 2]]))["W"])                   # no ranking information at all
    rng = np.random.default_rng(0)
    assert S.kendalls_w(rng.normal(size=(40, 6)))["W"] < 0.15                                    # random rankings: W near 0


def test_top_k_counts_and_summary_statistics():
    sc = pd.DataFrame({"a": [5.0, 5, 1, 5], "b": [4.0, 1, 5, 1], "c": [3.0, 4, 4, 4], "d": [1.0, 3, 3, 3]})
    top = S.top_k_counts(sc, 3)
    assert top.to_dict() == {"a": 3, "b": 2, "c": 4, "d": 3}                                       # per fold: {abc}, {acd}, {bcd}, {acd}
    s = S.summarise(sc.assign(held_out=list("wxyz"), n_test_rows=1), list(sc.columns), {"a": "A"}).set_index("feature")
    assert s.loc["a", "mean_abs_shap"] == pytest.approx(4.0) and s.loc["a", "sd_across_folds"] == pytest.approx(np.std([5, 5, 1, 5], ddof=1))
    assert s.loc["a", "top3_folds"] == 3 and s.loc["a", "top3_share"] == pytest.approx(0.75) and s.loc["a", "label"] == "A" and s.loc["b", "label"] == "b"
    assert list(S.summarise(sc.assign(held_out="x", n_test_rows=1), list(sc.columns), {})["feature"])[0] == "a"       # sorted by mean |SHAP|


def test_missing_indicator_columns_are_summed_into_their_base_feature():
    vals = np.array([[1.0, 2.0, 0.5], [-1.0, 3.0, -0.25]])
    g = S.group_indicators(vals, ["stress", "stress_lag1", "missingindicator_stress_lag1"])
    assert list(g.columns) == ["stress", "stress_lag1"] and np.allclose(g["stress_lag1"], [2.5, 2.75]) and np.allclose(g["stress"], [1.0, -1.0])


@pytest.fixture(scope="module")
def pm_frame():
    return labelled(build_features(generate(SCMConfig(n_participants=6, n_days=70, seed=13, effect_scale=1.5))))


@pytest.mark.parametrize("kind", ["random_forest", "ridge"])
def test_pmdata_fold_shap_is_additive_and_only_on_the_held_out_participant(pm_frame, kind):
    splits = participant_splits(pm_frame)
    tr, te = splits[2]
    train, test = pm_frame.iloc[tr], pm_frame.iloc[te]
    assert set(train["participant_id"]).isdisjoint(set(test["participant_id"])) and test["participant_id"].nunique() == 1
    r = S.fold_shap_pmdata(train, test, kind)
    assert r["values"].shape[0] == len(test)                                                      # one explanation per HELD-OUT row, none for training rows
    assert np.allclose(r["values"].sum(axis=1) + r["expected"], r["estimator_output"], atol=1e-6)    # local accuracy
    assert set(r["grouped"].columns) <= set(FEATURE_SETS["stress_baseline"]) and len(r["grouped"]) == len(test)
    assert np.allclose(r["grouped"].sum(axis=1), r["values"].sum(axis=1))                         # grouping the indicators loses nothing


def test_ridge_fold_shap_is_coefficient_times_centred_input(pm_frame):
    from app.modeling import S2SModel
    tr, te = participant_splits(pm_frame)[0]
    train, test = pm_frame.iloc[tr], pm_frame.iloc[te]
    m = S2SModel(kind="ridge", feature_set="stress_baseline").fit(train, calibrate=False)
    imp, sc, est = m.estimator.steps[0][1], m.estimator.steps[1][1], m.estimator.steps[-1][1]
    a, b = sc.transform(imp.transform(m._X(train))), sc.transform(imp.transform(m._X(test)))
    r = S.fold_shap_pmdata(train, test, "ridge")
    assert np.allclose(r["values"], (b - a.mean(axis=0)) * est.coef_, atol=1e-8)                   # background = the training data


def test_per_fold_table_has_one_row_per_participant_with_identical_folds(pm_frame):
    feats = list(FEATURE_SETS["stress_baseline"])
    splits = participant_splits(pm_frame)
    t = S.per_fold_table(pm_frame, "ridge", S.fold_shap_pmdata, feats, splits)
    assert len(t) == pm_frame["participant_id"].nunique() == len(splits)
    assert sorted(t["held_out"]) == sorted(pm_frame["participant_id"].unique())
    counts = pm_frame.groupby("participant_id").size()
    assert all(t.set_index("held_out")["n_test_rows"].loc[p] == counts[p] for p in counts.index)
    assert (t[feats].fillna(0) >= 0).all().all() and t[feats].notna().all().all()
    # the training set of each fold never contains the held-out participant
    seen = []

    def spy(train, test, kind):
        seen.append((set(train["participant_id"]), set(test["participant_id"])))
        return S.fold_shap_pmdata(train, test, kind)

    S.per_fold_table(pm_frame, "ridge", spy, feats, splits)
    assert all(tr.isdisjoint(te) and len(te) == 1 for tr, te in seen)


@pytest.mark.parametrize("kind", ["random_forest", "ridge"])
def test_lifesnaps_fold_shap_is_additive_on_the_e14_model(kind):
    cal = {"night_counts": np.full(6, 45), "person_share": np.array([0.1, 0.25, 0.4, 0.6]), "n_answer_probs": {1: 0.3, 2: 0.4, 3: 0.3}, "share_lag1": 0.2,
           "share_within_sd": 0.3, "se_mean": 87.0, "se_between_sd": 2.0, "se_within_sd": 3.5, "se_lag1": 0.2, "n_participants": 6}
    fr = L.analysis_frame(L.features_from_panel(P.simulate_panel(cal, 3.0, 17, 0.4, 1.0)), 5)
    tr, te = participant_splits(fr)[1]
    r = S.fold_shap_lifesnaps(fr.iloc[tr], fr.iloc[te], kind)
    assert r["values"].shape[0] == len(te) and np.allclose(r["values"].sum(axis=1) + r["expected"], r["estimator_output"], atol=1e-6)
    assert set(r["grouped"].columns) <= {"t1", "t3", "tdev", "_baseline"}
    table = S.per_fold_table(fr, kind, S.fold_shap_lifesnaps, list(L.INPUTS) + ["_baseline"])
    assert len(table) == fr["participant_id"].nunique() and table[list(L.INPUTS) + ["_baseline"]].notna().all().all()


def test_stability_figure_has_no_title_and_saves_at_300_dpi(tmp_path):
    from PIL import Image
    import matplotlib.pyplot as plt
    summ = pd.DataFrame({"feature": ["a", "b"], "label": ["A", "B"], "mean_abs_shap": [0.2, 0.1], "sd_across_folds": [0.05, 0.02]})
    fig = S.stability_figure(summ)
    assert fig._suptitle is None and all(ax.get_title() == "" for ax in fig.axes) and fig.axes[0].get_xlabel()
    p = tmp_path / "f.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    with Image.open(p) as im:
        assert round(im.info["dpi"][0]) == 300
