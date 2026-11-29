"""SHAP stability across the leave-one-participant-out folds: PMData (night-filtered, folds as in E6) and LifeSnaps (E14 primary analysis set).

    python scripts/run_shap_stability.py

Writes only new files: results/revision/shap_folds_<model>.csv (PMData), shap_folds_lifesnaps_<model>.csv, shap_stability_summary.csv,
shap_stability_kendall.csv and results/figures/shap_stability_<model>.png / shap_stability_lifesnaps_<model>.png. Existing results are untouched.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, lifesnaps as L, shap_stability as S  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.evaluation import participant_splits  # noqa: E402
from app.features import FEATURE_SETS, build_features, labelled  # noqa: E402

MODELS = ["random_forest", "ridge"]


def run_dataset(name: str, frame: pd.DataFrame, fold_fn, features: list[str], labels: dict, out_dir: Path, fig_dir: Path, prefix: str):
    splits = participant_splits(frame)
    summaries, kendall = [], []
    for kind in MODELS:
        table = S.per_fold_table(frame, kind, fold_fn, features, splits)
        table.round(6).to_csv(out_dir / f"shap_folds_{prefix}{kind}.csv", index=False)
        summ = S.summarise(table, features, labels)
        summ.insert(0, "model", kind)
        summ.insert(0, "dataset", name)
        summaries.append(summ)
        k = S.kendalls_w(table[features].to_numpy())
        kendall.append({"dataset": name, "model": kind, **k})
        fig = S.stability_figure(summ)
        fig.savefig(fig_dir / f"shap_stability_{prefix}{kind}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"\n=== {name} / {kind}: {len(table)} folds ({int(table['n_test_rows'].min())}-{int(table['n_test_rows'].max())} held-out rows each) ===")
        print(summ[["label", "mean_abs_shap", "sd_across_folds", "top3_folds", "mean_rank"]].round(3).to_string(index=False))
        print(f"Kendall's W = {k['W']:.3f} (chi2 = {k['chi2']:.1f}, df = {k['df']}, p = {k['p_value']:.2g}; {k['n_folds']} folds x {k['n_features']} features)", flush=True)
    return pd.concat(summaries, ignore_index=True), pd.DataFrame(kendall)


def main():
    out_dir = config.RESULTS_DIR / "revision"
    fig_dir = config.RESULTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    # PMData, night-filtered, same features and leave-one-participant-out folds as E6
    real = labelled(build_features(pmdata_loader.load_pmdata()))
    pm_feats = list(FEATURE_SETS["stress_baseline"])
    s1, k1 = run_dataset("PMData", real, S.fold_shap_pmdata, pm_feats, S.PMDATA_LABELS, out_dir, fig_dir, "")
    # LifeSnaps, E14 primary analysis set (>= 20 eligible nights)
    d, h = L.load_raw(config.LIFESNAPS_DIR)
    frame = L.analysis_frame(L.features_from_panel(L.build_panel(d, h)), 20)
    ls_feats = list(L.INPUTS) + ["_baseline"]
    s2, k2 = run_dataset("LifeSnaps", frame, S.fold_shap_lifesnaps, ls_feats, S.LIFESNAPS_LABELS, out_dir, fig_dir, "lifesnaps_")
    pd.concat([s1, s2], ignore_index=True).round(6).to_csv(out_dir / "shap_stability_summary.csv", index=False)
    pd.concat([k1, k2], ignore_index=True).round(6).to_csv(out_dir / "shap_stability_kendall.csv", index=False)


if __name__ == "__main__":
    main()
