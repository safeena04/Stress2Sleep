"""SHAP stability across the leave-one-participant-out folds (PMData as in E6; LifeSnaps as in E14).

In every outer fold the model is fitted on the training participants only and SHAP values are computed on the HELD-OUT participant's rows
(TreeExplainer for the random forest; LinearExplainer for ridge, with the training data as background). Missing-value indicator columns that the
imputer adds are summed into their base feature (they exist only in folds where the training data had missing values). SHAP describes the model, not causation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from app.evaluation import participant_splits

PMDATA_LABELS = {"stress": "Stress today", "stress_roll3": "Stress, 3-day mean", "stress_delta": "Stress change vs yesterday",
                 "stress_dev": "Stress vs own past average", "stress_z": "Stress z-score (own history)", "stress_streak": "Consecutive high-stress days",
                 "stress_lag1": "Stress yesterday", "se_baseline": "Personal SE baseline"}
LIFESNAPS_LABELS = {"t1": "Tension share, day D-1", "t3": "Tension share, mean D-3..D-1", "tdev": "Tension vs own past mean", "_baseline": "Personal SE baseline"}


def group_indicators(values: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Sum the SHAP values of each missing-value indicator into its base feature (SHAP values are additive)."""
    base = [n.replace("missingindicator_", "") for n in names]
    df = pd.DataFrame(values, columns=names)
    return df.T.groupby(base, sort=False).sum().T


def _explain(est, kind: str, imputer, scaler, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """(SHAP values for X_test, expected value, estimator output on X_test, column names)."""
    import shap
    names = [str(n) for n in imputer.get_feature_names_out(list(X_train.columns))]
    imp_te = imputer.transform(X_test)
    if kind == "random_forest":
        ex = shap.TreeExplainer(est)
        vals = np.asarray(ex.shap_values(imp_te, check_additivity=True))
        pred = est.predict(imp_te)
    elif kind == "ridge":
        sc_tr = scaler.transform(imputer.transform(X_train))
        sc_te = scaler.transform(imp_te)
        ex = shap.LinearExplainer(est, shap.maskers.Independent(sc_tr, max_samples=len(sc_tr)))
        vals = np.asarray(ex.shap_values(sc_te))
        pred = est.predict(sc_te)
    else:
        raise ValueError(kind)
    return vals, float(np.ravel(ex.expected_value)[0]), pred, names


def fold_shap_pmdata(train: pd.DataFrame, test: pd.DataFrame, kind: str) -> dict:
    """Fit the E6 configuration (stress_baseline, expanding baseline, no weights) on ``train`` and explain ``test``."""
    from app.modeling import S2SModel
    m = S2SModel(kind=kind, feature_set="stress_baseline", baseline_mode="expanding", sample_weighting="none").fit(train, calibrate=False)
    steps = m.estimator.steps
    imputer, scaler, est = steps[0][1], (steps[1][1] if kind == "ridge" else None), steps[-1][1]
    vals, expected, pred, names = _explain(est, kind, imputer, scaler, m._X(train), m._X(test))
    return {"values": vals, "expected": expected, "estimator_output": pred, "names": names, "grouped": group_indicators(vals, names)}


def fold_shap_lifesnaps(train: pd.DataFrame, test: pd.DataFrame, kind: str) -> dict:
    """The E14 model (inputs t1, t3, tdev + the personal baseline, anchored target) fitted on ``train`` and explained on ``test``."""
    from app.lifesnaps import INPUTS, _estimator
    y = train["y"].to_numpy(float)
    train_mean = float(np.mean(y))
    b_tr = train["baseline"].fillna(train_mean).to_numpy()
    b_te = test["baseline"].fillna(train_mean).to_numpy()
    X_tr, X_te = train[INPUTS].assign(_baseline=b_tr), test[INPUTS].assign(_baseline=b_te)
    pipe = _estimator(kind).fit(X_tr, y - b_tr)
    steps = pipe.steps
    imputer, scaler, est = steps[0][1], (steps[1][1] if kind == "ridge" else None), steps[-1][1]
    vals, expected, pred, names = _explain(est, kind, imputer, scaler, X_tr, X_te)
    return {"values": vals, "expected": expected, "estimator_output": pred, "names": names, "grouped": group_indicators(vals, names)}


def per_fold_table(frame: pd.DataFrame, kind: str, fold_fn, features: list[str], splits=None) -> pd.DataFrame:
    """One row per outer fold: the held-out participant, its number of rows and the mean |SHAP| of every feature on those rows."""
    splits = splits if splits is not None else participant_splits(frame)
    rows = []
    for tr, te in splits:
        train, test = frame.iloc[tr], frame.iloc[te]
        res = fold_fn(train, test, kind)
        g = res["grouped"].reindex(columns=features).abs().mean(axis=0)
        rows.append({"held_out": ",".join(sorted(set(test["participant_id"]))), "n_test_rows": int(len(test)), **g.to_dict()})
    return pd.DataFrame(rows)


def kendalls_w(scores: np.ndarray) -> dict:
    """Kendall's W of the feature rankings: rows = raters (folds), columns = features; a feature's rank in a fold is by descending score
    (rank 1 = largest); ties get average ranks and the tie correction is applied. chi2 = m (n - 1) W with n - 1 df."""
    x = np.asarray(scores, float)
    m, n = x.shape
    ranks = np.vstack([stats.rankdata(-row, method="average") for row in x])
    s = float(((ranks.sum(axis=0) - m * (n + 1) / 2) ** 2).sum())
    t = 0.0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        t += float(((counts ** 3) - counts).sum())
    denom = m ** 2 * (n ** 3 - n) - m * t
    w = 12 * s / denom if denom > 0 else float("nan")
    chi2 = m * (n - 1) * w
    return {"W": float(w), "chi2": float(chi2), "df": int(n - 1), "p_value": float(stats.chi2.sf(chi2, n - 1)), "n_folds": int(m), "n_features": int(n)}


def top_k_counts(scores: pd.DataFrame, k: int = 3) -> pd.Series:
    """In how many folds each feature is among the k largest mean |SHAP| (ties broken by column order)."""
    top = scores.apply(lambda r: set(r.sort_values(ascending=False, kind="stable").index[:k]), axis=1)
    return pd.Series({c: int(sum(c in s for s in top)) for c in scores.columns})


def summarise(table: pd.DataFrame, features: list[str], labels: dict, k: int = 3) -> pd.DataFrame:
    sc = table[features]
    ranks = sc.apply(lambda r: stats.rankdata(-r.to_numpy(), method="average"), axis=1, result_type="expand")
    ranks.columns = features
    out = pd.DataFrame({"feature": features, "label": [labels.get(f, f) for f in features], "mean_abs_shap": sc.mean().to_numpy(),
                        "sd_across_folds": sc.std(ddof=1).to_numpy(), "min_over_folds": sc.min().to_numpy(), "max_over_folds": sc.max().to_numpy(),
                        f"top{k}_folds": top_k_counts(sc, k).reindex(features).to_numpy(), "n_folds": len(sc),
                        "mean_rank": ranks.mean().to_numpy()})
    out[f"top{k}_share"] = out[f"top{k}_folds"] / len(sc)
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def stability_figure(summary: pd.DataFrame, xlabel: str = "Mean |SHAP| on the held-out participant (SE points); bars = mean over folds, whiskers = SD across folds"):
    import matplotlib.pyplot as plt
    s = summary.sort_values("mean_abs_shap", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.2 + 0.18 * len(s)))
    ax.barh(range(len(s)), s["mean_abs_shap"], xerr=s["sd_across_folds"], color="#0072B2", ecolor="#222222", capsize=3, error_kw={"lw": 1.3})
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s["label"], fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.tick_params(axis="x", labelsize=11)
    ax.grid(axis="y", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.text(0.99, -0.01, "Describes the model, not causation.", ha="right", va="bottom", fontsize=9, color="#555555", style="italic")
    return fig
