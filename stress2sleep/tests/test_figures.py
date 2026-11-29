"""The figure script only reads saved results, writes 8 figures as 300-dpi PNG + PDF, and puts no titles in them."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.synthetic import SCMConfig, generate
from app.features import build_features, labelled

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NEEDED = ["mmash/E13_participants.csv", "mmash/E13_correlations.csv", "pmdata/E11_oof_predictions.csv", "pmdata/E11_importance.csv", "pmdata/E6_oof_predictions.csv", "pmdata/E6_per_participant_mae.csv", "pmdata/E6_model_comparison.csv", "pmdata/whatif_curves.csv",
          "pmdata/E10_power.csv", "pmdata/E5_permutation_test.csv", "pmdata/E9_within_person.csv",
          "pmdata/E8_per_participant.csv", "pmdata/E9_hours.csv", "synthetic/E1_benchmark.csv",
          "synthetic/E6_model_comparison.csv"]
needs_results = pytest.mark.skipif(not all((RESULTS / f).exists() for f in NEEDED),
                                   reason="saved results not present")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mf():
    return _load("make_figures")


def _snapshot():
    return {str(p): p.stat().st_mtime_ns for p in RESULTS.rglob("*")
            if p.is_file() and "figures" not in p.parts and p.suffix in {".csv", ".json", ".md", ".txt"}}


@needs_results
def test_script_writes_eleven_figures_as_300dpi_png_and_pdf_without_touching_results(mf, tmp_path):
    from PIL import Image
    before = _snapshot()
    written = mf.main(RESULTS, tmp_path)
    assert _snapshot() == before                                           # reads results, never writes to them
    assert len(written) == 22 and len({p.stem for p in written}) == 11
    for p in written:
        assert p.exists() and p.stat().st_size > 5000
        if p.suffix == ".pdf":
            assert p.read_bytes()[:5] == b"%PDF-"
        else:
            with Image.open(p) as im:
                assert round(im.info["dpi"][0]) == 300 and round(im.info["dpi"][1]) == 300
                assert im.width > 1200 and im.height > 900
    assert [p.stem for p in written[::2]] == list(mf.BUILDERS)


@needs_results
def test_no_titles_and_every_axis_is_labelled_with_readable_fonts(mf):
    import matplotlib.pyplot as plt
    figs = mf.build_all(RESULTS)
    assert len(figs) == 11
    assert plt.rcParams["font.size"] >= 11 and plt.rcParams["xtick.labelsize"] >= 10
    for name, fig in figs.items():
        assert fig._suptitle is None, name
        for ax in fig.axes:
            assert ax.get_title() == "" and ax.get_title("left") == "" and ax.get_title("right") == "", name
            # a categorical axis (named groups) is labelled by its tick labels, a numeric axis by its axis label
            assert ax.get_xlabel().strip() or any(t.get_text().strip() for t in ax.get_xticklabels()),                 f"{name}: x axis has no label"
            assert ax.get_ylabel().strip() or any(t.get_text().strip() for t in ax.get_yticklabels()),                 f"{name}: y axis has no label"
        plt.close(fig)


def test_figure_script_does_not_import_or_run_the_experiments():
    src = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
    for forbidden in ["run_experiments", "S2SModel", "participant_cv", "app.modeling", "app.evaluation",
                      "stress_permutation_test", "run_power_analysis", "fit("]:
        assert forbidden not in src, forbidden


def test_missing_input_gives_a_clear_error(mf, tmp_path):
    with pytest.raises(FileNotFoundError, match="E6_oof_predictions.csv"):
        mf.main(tmp_path, tmp_path / "out")


def test_matplotlib_is_a_declared_dependency():
    assert any(line.strip().startswith("matplotlib") for line in (ROOT / "requirements.txt").read_text().splitlines())


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean(mf):
    v = np.array([1.5, 2.0, 2.2, 2.9, 3.4, 10.0, 2.1, 1.9])
    lo, hi = mf.bootstrap_mean_ci(v)
    assert lo < v.mean() < hi and (lo, hi) == mf.bootstrap_mean_ci(v)
    assert lo >= v.min() and hi <= v.max()


def test_best_learner_excludes_baseline_and_post_hoc_models(mf):
    comp = pd.DataFrame({"model": ["personal_baseline", "mixed_effects_anchored", "ridge", "random_forest"],
                         "mae_mean": [2.17, 2.10, 2.19, 2.18], "post_hoc": [False, True, False, False]})
    assert mf.best_learner_vs_baseline(comp) == "random_forest"


# ------------------------------------------------------------------------------------------ what-if export helper
def test_whatif_export_curves_hgb_vs_monotone_for_a_held_out_participant():
    ex = _load("export_whatif_curves")
    f = labelled(build_features(generate(SCMConfig(n_participants=6, n_days=80, seed=31, effect_scale=2.0))))
    pid = ex.default_participant(f)
    assert pid == f.groupby("participant_id").size().idxmax() or f.groupby("participant_id").size()[pid] == \
        f.groupby("participant_id").size().max()
    out = ex.whatif_table(f, pid)
    assert set(out["model"]) == {"hgb", "hgb_monotone"} and len(out) == 10
    assert sorted(out["stress_level"].unique()) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert (out["pred_se_q10"] <= out["pred_se_mean"] + 1e-9).all() and (out["pred_se_mean"] <= out["pred_se_q90"] + 1e-9).all()
    mono = out[out["model"] == "hgb_monotone"].sort_values("stress_level")["pred_se_mean"].to_numpy()
    assert (np.diff(mono) <= 1e-6).all()                                   # the monotone model never rises with stress
    assert out["participant_id"].nunique() == 1 and out["n_days"].nunique() == 1
    with pytest.raises(ValueError):
        ex.whatif_table(f, "nobody")
