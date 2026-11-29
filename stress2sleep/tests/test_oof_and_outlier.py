"""E6 out-of-fold export, the pooled-MAE cluster bootstrap behind figure 1, and the outlier sensitivity note."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.synthetic import SCMConfig, generate
from app.features import build_features, labelled

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_t", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner():
    return _load("run_experiments")


@pytest.fixture(scope="module")
def mf():
    return _load("make_figures")


def _oof(n_people=6, days=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m, bias in [("personal_baseline", 0.0), ("ridge", 0.3), ("last_night", 1.0)]:
        for i in range(n_people):
            n = days + 7 * i                                           # unequal numbers of nights per person
            y = 88 + rng.normal(0, 3, n)
            rows.append(pd.DataFrame({"seed": 0, "model": m, "participant_id": f"p{i:02d}",
                                      "date": pd.date_range("2020-01-01", periods=n), "se_next": y,
                                      "oof_pred": y + rng.normal(bias, 2, n)}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------------------------------ OOF export
def test_e6_oof_collection_does_not_change_any_result(runner):
    f = labelled(build_features(generate(SCMConfig(n_participants=5, n_days=60, seed=9))))
    models = [("personal_baseline", "personal_baseline"), ("ridge", "ridge"), ("last_night", "last_night")]
    t0, text0, _ = runner.e6({0: f}, source="synthetic", models=models)
    collected = []
    t1, text1, _ = runner.e6({0: f}, source="synthetic", models=models, oof=collected)
    for name in ["E6_model_comparison", "E6_per_participant_mae", "E6_pairwise_tests"]:
        a, b = t0[name], t1[name]
        cols = [c for c in a.columns if "runtime" not in c]
        pd.testing.assert_frame_equal(a[cols], b[cols])
    oof = pd.concat(collected, ignore_index=True)
    assert set(oof["model"]) == {"personal_baseline", "ridge", "last_night"}
    assert len(oof) == 3 * len(f) and oof["oof_pred"].notna().all()
    # pooled MAE from the saved row-level predictions is exactly the table's MAE
    pooled = (oof["se_next"] - oof["oof_pred"]).abs().groupby(oof["model"]).mean()
    for m in pooled.index:
        assert pooled[m] == pytest.approx(t1["E6_model_comparison"].set_index("model").loc[m, "mae_mean"], abs=1e-9)


def test_check_against_saved_detects_a_match_and_a_mismatch(tmp_path):
    ex = _load("export_e6_oof")
    oof = _oof()
    err = (oof["se_next"] - oof["oof_pred"]).abs()
    pooled = err.groupby(oof["model"]).mean()
    per = err.groupby([oof["participant_id"], oof["model"]]).mean().unstack().round(4)
    pd.DataFrame({"model": pooled.index, "mae_mean": pooled.round(4).to_numpy()}).to_csv(
        tmp_path / "E6_model_comparison.csv", index=False)
    per.reset_index().to_csv(tmp_path / "E6_per_participant_mae.csv", index=False)
    assert ex.check_against_saved(oof, tmp_path)["all_reproduced"]
    bad = pd.read_csv(tmp_path / "E6_model_comparison.csv")
    bad.loc[bad["model"] == "ridge", "mae_mean"] += 0.01
    bad.to_csv(tmp_path / "E6_model_comparison.csv", index=False)
    chk = ex.check_against_saved(oof, tmp_path)
    assert not chk["all_reproduced"] and not chk["models"]["ridge"]["reproduced"]


# ------------------------------------------------------------------------------------------ figure 1 statistic
def test_pooled_difference_matches_the_pooled_maes_and_is_a_cluster_bootstrap(mf):
    oof = _oof()
    d = mf.pooled_diff_cluster_bootstrap(oof)
    err = (oof["se_next"] - oof["oof_pred"]).abs()
    pooled = err.groupby(oof["model"]).mean()
    assert set(d["model"]) == {"ridge", "last_night"}
    for _, r in d.iterrows():
        assert r["pooled_mae"] == pytest.approx(pooled[r["model"]])
        assert r["diff"] == pytest.approx(pooled[r["model"]] - pooled["personal_baseline"])
        assert r["lo"] < r["diff"] < r["hi"]
    assert d.attrs["reference_mae"] == pytest.approx(pooled["personal_baseline"])
    assert d.equals(mf.pooled_diff_cluster_bootstrap(oof))                         # deterministic
    # the interval is a participant-level one: with one huge-error participant it widens a lot vs row-level noise
    big = oof.copy()
    big.loc[(big["participant_id"] == "p00") & (big["model"] == "ridge"), "oof_pred"] += 20
    wide = mf.pooled_diff_cluster_bootstrap(big).set_index("model").loc["ridge"]
    assert (wide["hi"] - wide["lo"]) > 3 * (d.set_index("model").loc["ridge", "hi"] - d.set_index("model").loc["ridge", "lo"])


def test_figure1_is_drawn_from_the_pooled_oof_file_and_legacy_figure_is_kept(mf):
    assert "fig1_legacy_per_participant" in mf.BUILDERS and "fig1_e6_pmdata_pooled_mae_diff" in mf.BUILDERS
    src = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
    assert "E6_oof_predictions.csv" in src and "axvline(0" in src


# ------------------------------------------------------------------------------------------ outlier note
def test_outlier_is_found_and_sensitivity_excludes_only_that_person():
    note = _load("e6_outlier_note")
    oof = _oof()
    big = oof.copy()
    big.loc[big["participant_id"] == "p03", "oof_pred"] += 15
    per = pd.DataFrame({"participant_id": [f"p{i:02d}" for i in range(6)],
                        "personal_baseline": [2.0, 2.2, 2.1, 10.5, 1.9, 2.0]})
    assert note.find_outlier(per) == "p03"
    t = note.pooled_with_without(big, "p03").set_index("model")
    assert (t["pooled_mae_without"] < t["pooled_mae_all"]).all()
    assert t["n_rows_without"].iloc[0] == t["n_rows_all"].iloc[0] - int((big["participant_id"].eq("p03")
                                                                           & big["model"].eq("ridge")).sum())
    keep = big[big["participant_id"] != "p03"]
    exp = (keep["se_next"] - keep["oof_pred"]).abs().groupby(keep["model"]).mean()
    assert np.allclose(t["pooled_mae_without"], exp.reindex(t.index))
    assert t.loc["personal_baseline", "minus_baseline_all"] == 0 and t.loc["personal_baseline", "minus_baseline_without"] == 0
