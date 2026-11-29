"""SHAP is a descriptive explanation of the fitted models: it describes the model, not causation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import shap_explain as S
from app.data.synthetic import SCMConfig, generate
from app.features import build_features, labelled

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def feats():
    return labelled(build_features(generate(SCMConfig(n_participants=8, n_days=90, seed=41, effect_scale=2.0))))


@pytest.fixture(scope="module")
def fitted(feats):
    models = S.fit_models(feats)
    return models, {k: S.compute_shap(m, feats) for k, m in models.items()}


def test_models_use_the_e6_settings_and_both_explainers_are_available(fitted):
    models, res = fitted
    assert set(models) == {"random_forest", "ridge"}
    for m in models.values():
        assert m.feature_set == "stress_baseline" and m.baseline_mode == "expanding" and m.sample_weighting == "none"
        assert m.anchor_baseline
    assert set(res) == {"random_forest", "ridge"}


@pytest.mark.parametrize("kind", ["random_forest", "ridge"])
def test_shap_values_are_additive_and_aligned(fitted, feats, kind):
    _, res = fitted
    r = res[kind]
    assert r["values"].shape == (len(feats), len(r["names"])) and np.isfinite(r["values"]).all()
    # local accuracy: base value + sum of SHAP values = the estimator's prediction of (SE - baseline)
    assert np.allclose(r["values"].sum(axis=1) + r["expected"], r["estimator_prediction"], atol=1e-6)
    base = {n.replace("missingindicator_", "") for n in r["names"]}
    assert {"stress", "stress_dev", "se_baseline", "stress_lag1"} <= base


def test_ridge_shap_equals_coefficient_times_centred_input(fitted, feats):
    models, res = fitted
    est = models["ridge"].estimator.steps[-1][1]
    imputed, scaled, names = S._transform(models["ridge"], feats)
    expected = (scaled - scaled.mean(axis=0)) * est.coef_
    assert np.allclose(res["ridge"]["values"], expected, atol=1e-8)


def test_mean_abs_table_is_ranked_labelled_and_blocked(fitted):
    _, res = fitted
    t = S.mean_abs_table(res["random_forest"], "random_forest")
    assert list(t["rank"]) == sorted(t["rank"]) and t["mean_abs_shap"].is_monotonic_decreasing
    assert t["share_of_total"].sum() == pytest.approx(1.0)
    assert set(t["block"]) <= set(S.IMPORTANCE_BLOCKS) | {"other"} and "other" not in set(t["block"])
    assert t.loc[t["feature"] == "se_baseline", "block"].iloc[0] == "personal_se_baseline"
    ind = t[t["is_missing_indicator"]]
    assert ind["label"].str.startswith("missing: ").all() and (ind["feature"].str.startswith("missingindicator_")).all()
    assert t["label"].notna().all() and (t["mean_abs_shap"] >= 0).all()


def test_block_mapping():
    assert S.block_of("stress_dev") == "today_stress_features"
    assert S.block_of("missingindicator_stress_delta") == "today_stress_features"
    assert S.block_of("stress_lag1") == "yesterday_stress" and S.block_of("se_baseline") == "personal_se_baseline"
    assert S.block_of("unknown_thing") == "other"


def test_block_comparison_uses_the_existing_permutation_importance(fitted, feats):
    from app.evaluation import block_permutation_importance
    models, res = fitted
    c = S.block_comparison(models["random_forest"], feats, res["random_forest"], "random_forest")
    perm = block_permutation_importance(models["random_forest"], feats, S.IMPORTANCE_BLOCKS, n_repeats=10, seed=0)
    for _, r in c.iterrows():
        assert r["permutation_mae_increase"] == pytest.approx(perm[r["block"]]["mae_increase"])
    assert set(c["block"]) == {"today_stress_features", "yesterday_stress", "personal_se_baseline"}
    b = c[c["block"] == "personal_se_baseline"].iloc[0]
    assert b["shap_block_mean_abs_with_anchor"] > b["shap_block_mean_abs"]        # the anchor carries the baseline level
    assert c["rank_permutation"].is_monotonic_increasing


def test_figures_have_no_title_carry_the_disclaimer_and_save_as_300dpi_png_and_pdf(fitted, tmp_path):
    from PIL import Image
    import matplotlib.pyplot as plt
    _, res = fitted
    t = S.mean_abs_table(res["ridge"], "ridge")
    for fig, stem in [(S.beeswarm_figure(res["ridge"]), "b"), (S.bar_figure(t), "bar")]:
        assert fig._suptitle is None and all(ax.get_title() == "" for ax in fig.axes)
        assert any(S.DISCLAIMER in x.get_text() for x in fig.texts)
        png, pdf = S.save_figure(fig, tmp_path, stem)
        assert pdf.read_bytes()[:5] == b"%PDF-"
        with Image.open(png) as im:
            assert round(im.info["dpi"][0]) == 300
        plt.close(fig)


def test_script_writes_only_new_shap_files(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("run_shap_under_test", ROOT / "scripts" / "run_shap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(mod.pmdata_loader, "load_pmdata",
                        lambda: generate(SCMConfig(n_participants=6, n_days=80, seed=42, effect_scale=1.5)))
    (tmp_path / "pmdata").mkdir()
    (tmp_path / "pmdata" / "E6_summary.md").write_text("existing", encoding="utf-8")
    mod.main()
    made = {str(p.relative_to(tmp_path)).replace("\\", "/") for p in tmp_path.rglob("*") if p.is_file()}
    figs = {f"figures/shap_{kind}_{m}.{ext}" for kind in ("beeswarm", "bar") for m in ("random_forest", "ridge")
            for ext in ("png", "pdf")}
    assert made == figs | {"figures/shap_mean_abs.csv", "pmdata/SHAP_block_comparison.csv", "pmdata/SHAP_summary.md",
                           "pmdata/E6_summary.md"}
    assert (tmp_path / "pmdata" / "E6_summary.md").read_text(encoding="utf-8") == "existing"   # untouched
    csv = pd.read_csv(tmp_path / "figures" / "shap_mean_abs.csv")
    assert {"model", "feature", "label", "block", "mean_abs_shap", "rank"} <= set(csv.columns)
    assert set(csv["model"]) == {"random_forest", "ridge"}
    text = (tmp_path / "pmdata" / "SHAP_summary.md").read_text(encoding="utf-8")
    assert "Describes the model, not causation" in text and "block permutation importance" in text
    assert "TreeExplainer" in text and "LinearExplainer" in text


def test_shap_is_a_declared_dependency():
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    assert any(line.strip().startswith("shap") for line in lines)
