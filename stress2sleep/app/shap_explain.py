"""SHAP explanations of the fitted PMData models (descriptive: SHAP describes the model, not causation).

SHAP values here explain what the *fitted model* does with its inputs on the rows it was fitted on. They say
nothing about what would happen if a person's stress were changed, and a large SHAP value for a feature means
the model uses it, not that it affects sleep. The models predict the anchored target (SE minus the personal
baseline), so SHAP values are in SE points relative to the personal baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.evaluation import block_permutation_importance
from app.features import BASELINE_FEATURES, CONTEXT_FEATURES, LAG_FEATURES, STRESS_FEATURES
from app.modeling import S2SModel

DISCLAIMER = "Describes the model, not causation."
IMPORTANCE_BLOCKS = {  # same blocks as app.pipeline (the existing block permutation importance)
    "today_stress_features": STRESS_FEATURES,
    "yesterday_stress": LAG_FEATURES,
    "personal_se_baseline": BASELINE_FEATURES,
    "context": CONTEXT_FEATURES,
}
NICE = {
    "stress": "Stress today", "stress_roll3": "Stress, 3-day mean", "stress_delta": "Stress change vs yesterday",
    "stress_dev": "Stress vs own past average", "stress_z": "Stress z-score (own history)",
    "stress_streak": "Consecutive high-stress days", "stress_lag1": "Stress yesterday",
    "se_baseline": "Personal SE baseline",
}
MODELS = {"random_forest": "Random forest", "ridge": "Ridge"}


def block_of(feature: str) -> str:
    """Importance block of a (possibly missing-indicator) model input."""
    base = feature.replace("missingindicator_", "")
    for block, cols in IMPORTANCE_BLOCKS.items():
        if base in cols:
            return block
    return "other"


def nice_name(feature: str) -> str:
    if feature.startswith("missingindicator_"):
        return "missing: " + NICE.get(feature[len("missingindicator_"):], feature[len("missingindicator_"):])
    return NICE.get(feature, feature)


def fit_models(feats: pd.DataFrame) -> dict[str, S2SModel]:
    """The E6 configuration (feature set stress_baseline, expanding baseline, no weights) fitted on ALL rows."""
    return {k: S2SModel(kind=k, feature_set="stress_baseline", baseline_mode="expanding",
                        sample_weighting="none").fit(feats, calibrate=False) for k in MODELS}


def _transform(model: S2SModel, feats: pd.DataFrame):
    """(imputed, scaled-or-None, names): the matrix the final estimator actually sees."""
    pipe = model.estimator
    X = model._X(feats)
    imputer = pipe.steps[0][1]
    names = [str(n) for n in imputer.get_feature_names_out(list(X.columns))]
    imputed = imputer.transform(X)
    scaled = pipe.steps[1][1].transform(imputed) if model.kind == "ridge" else None
    return imputed, scaled, names


def compute_shap(model: S2SModel, feats: pd.DataFrame) -> dict:
    """SHAP values of the model's anchored-residual output. Random forest: TreeExplainer; ridge: LinearExplainer
    (on the standardised inputs the ridge was fitted on). ``sum(shap) + expected_value`` equals the estimator's
    prediction of (SE - personal baseline)."""
    import shap
    imputed, scaled, names = _transform(model, feats)
    est = model.estimator.steps[-1][1]
    if model.kind == "random_forest":
        ex = shap.TreeExplainer(est)
        values = np.asarray(ex.shap_values(imputed, check_additivity=True))
        pred_in = imputed
    elif model.kind == "ridge":
        ex = shap.LinearExplainer(est, shap.maskers.Independent(scaled, max_samples=len(scaled)))
        values = np.asarray(ex.shap_values(scaled))
        pred_in = scaled
    else:
        raise ValueError(f"no SHAP explainer set up for {model.kind!r}")
    exp = float(np.ravel(ex.expected_value)[0])
    return {"values": values, "expected": exp, "data": pd.DataFrame(imputed, columns=names),
            "names": names, "estimator_prediction": est.predict(pred_in)}


def mean_abs_table(res: dict, model_kind: str) -> pd.DataFrame:
    m = np.abs(res["values"]).mean(axis=0)
    t = pd.DataFrame({"model": model_kind, "feature": res["names"], "label": [nice_name(n) for n in res["names"]],
                      "block": [block_of(n) for n in res["names"]], "mean_abs_shap": m})
    t["is_missing_indicator"] = t["feature"].str.startswith("missingindicator_")
    t["share_of_total"] = t["mean_abs_shap"] / t["mean_abs_shap"].sum()
    t["rank"] = t["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    return t.sort_values("rank").reset_index(drop=True)


def block_comparison(model: S2SModel, feats: pd.DataFrame, res: dict, model_kind: str) -> pd.DataFrame:
    """Block-level SHAP next to the existing block permutation importance (same function and blocks as
    ``app.pipeline``: in-sample MAE increase when a block is shuffled).

    The permutation importance shuffles the block's columns of the data frame, and for ``se_baseline`` that also
    shuffles the baseline the target is anchored to. To compare like with like, the baseline block's SHAP is shown
    both for the learned part only and for the full prediction (anchor deviation from its mean + learned part)."""
    perm = block_permutation_importance(model, feats, IMPORTANCE_BLOCKS, n_repeats=10, seed=0)
    names, vals = res["names"], res["values"]
    rows = []
    for block in IMPORTANCE_BLOCKS:
        idx = [i for i, n in enumerate(names) if block_of(n) == block]
        if block not in perm or not idx:
            continue
        block_shap = vals[:, idx].sum(axis=1)                      # the block's total contribution per row
        row = {"model": model_kind, "block": block, "shap_block_mean_abs": float(np.abs(block_shap).mean()),
               "permutation_mae_increase": perm[block]["mae_increase"], "permutation_sd": perm[block]["sd"]}
        if block == "personal_se_baseline":
            anchor = model._anchor(feats)
            row["shap_block_mean_abs_with_anchor"] = float(np.abs(anchor - anchor.mean() + block_shap).mean())
        rows.append(row)
    t = pd.DataFrame(rows)
    if "shap_block_mean_abs_with_anchor" not in t:
        t["shap_block_mean_abs_with_anchor"] = np.nan
    t["shap_for_ranking"] = t["shap_block_mean_abs_with_anchor"].fillna(t["shap_block_mean_abs"])
    t["rank_shap"] = t["shap_for_ranking"].rank(ascending=False, method="min").astype(int)
    t["rank_permutation"] = t["permutation_mae_increase"].rank(ascending=False, method="min").astype(int)
    return t.sort_values("rank_permutation").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ figures
def _footnote(fig) -> None:
    fig.text(0.99, -0.015, DISCLAIMER, ha="right", va="bottom", fontsize=9, color="#555555", style="italic")


def beeswarm_figure(res: dict):
    import matplotlib.pyplot as plt
    import shap
    labels = [nice_name(n) for n in res["names"]]
    plt.close("all")
    shap.summary_plot(res["values"], res["data"].to_numpy(), feature_names=labels, show=False, plot_size=(8.2, 5.0),
                      max_display=len(labels))
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("SHAP value: effect on predicted SE relative to the personal baseline (SE points)", fontsize=11)
    ax.set_title("")
    ax.tick_params(labelsize=11)
    for a in fig.axes[1:]:
        a.tick_params(labelsize=10)
        a.set_ylabel(a.get_ylabel(), fontsize=11)
    fig.tight_layout()
    _footnote(fig)
    return fig


BLOCK_COLOURS = {"today_stress_features": "#0072B2", "yesterday_stress": "#56B4E9", "personal_se_baseline": "#D55E00",
                 "context": "#009E73", "other": "#8c8c8c"}
BLOCK_NAMES = {"today_stress_features": "Today's stress features", "yesterday_stress": "Yesterday's stress",
               "personal_se_baseline": "Personal SE baseline", "context": "Other context", "other": "Other"}


def bar_figure(table: pd.DataFrame):
    import matplotlib.pyplot as plt
    t = table.sort_values("mean_abs_shap", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh(range(len(t)), t["mean_abs_shap"], color=[BLOCK_COLOURS[b] for b in t["block"]])
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["label"], fontsize=11)
    ax.set_xlabel("Mean |SHAP value| (SE points relative to the personal baseline)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=11)
    ax.grid(axis="y", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLOCK_COLOURS[b]) for b in BLOCK_COLOURS if b in set(t["block"])]
    labels = [BLOCK_NAMES[b] for b in BLOCK_COLOURS if b in set(t["block"])]
    ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=10)
    fig.tight_layout()
    _footnote(fig)
    return fig


def save_figure(fig, out_dir, stem: str, dpi: int = 300) -> list:
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(p)
    return paths
