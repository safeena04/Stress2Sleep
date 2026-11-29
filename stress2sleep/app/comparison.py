"""Paired statistics over participants for model comparison (E6, E7).

The unit of analysis is the held-out participant: every model gets one MAE per participant (from the
same participant-held-out folds), and models are compared with paired tests across participants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Simple -> complex. Used only to break ties: when no model is significantly better than the rest,
# the simplest of the tied models is preferred (CLAUDE.md rule 5).
COMPLEXITY_ORDER = ["population_mean", "personal_baseline", "personal_baseline_ewm", "personal_baseline_shrunk",
                    "last_night", "ridge", "mixed_effects", "mixed_effects_anchored", "hgb_monotone", "hgb", "random_forest", "mlp",
                    "ensemble"]
ALPHA = 0.05


def per_participant_mae(data: pd.DataFrame, pred) -> pd.Series:
    """MAE of ``pred`` for each participant (index = participant_id)."""
    err = np.abs(data["se_next"].to_numpy(dtype=float) - np.asarray(pred, dtype=float))
    return pd.Series(err).groupby(data["participant_id"].to_numpy()).mean()


def holm_adjust(p) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def wilcoxon_p(a, b) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value; 1.0 when the two samples are identical."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(d, 0.0):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def friedman_test(mae: pd.DataFrame) -> dict:
    """Friedman test across all models (columns) over participants (rows) plus mean ranks (1 = lowest MAE)."""
    stat, p = stats.friedmanchisquare(*[mae[c].to_numpy() for c in mae.columns])
    return {"statistic": float(stat), "p_value": float(p), "n_participants": int(len(mae)),
            "n_models": int(mae.shape[1]), "mean_rank": mae.rank(axis=1).mean()}


def pairwise_vs(mae: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Each other model vs ``reference``: mean per-participant MAE difference (model - reference; negative =
    the model is better), Wilcoxon p, and Holm-adjusted p across these comparisons."""
    others = [c for c in mae.columns if c != reference]
    rows = [{"reference": reference, "model": m,
             "mean_mae_diff": float((mae[m] - mae[reference]).mean()),
             "wilcoxon_p": wilcoxon_p(mae[m], mae[reference])} for m in others]
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm_adjust(out["wilcoxon_p"])
    return out


def bootstrap_diff_ci(mae: pd.DataFrame, reference: str, n_boot: int = 2000, seed: int = 20240601,
                      level: float = 0.95) -> pd.DataFrame:
    """Percentile bootstrap CI of (model MAE - reference MAE), resampling participants with replacement.
    The same resamples are used for every model."""
    rng = np.random.default_rng(seed)
    n = len(mae)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo_q, hi_q = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    rows = []
    for m in [c for c in mae.columns if c != reference]:
        d = (mae[m] - mae[reference]).to_numpy()
        boot = d[idx].mean(axis=1)
        rows.append({"model": m, "ci_lo": float(np.percentile(boot, lo_q)), "ci_hi": float(np.percentile(boot, hi_q))})
    return pd.DataFrame(rows)


def simplest(models: list[str]) -> str:
    return min(models, key=lambda m: COMPLEXITY_ORDER.index(m) if m in COMPLEXITY_ORDER else len(COMPLEXITY_ORDER))


def verdict(best: str, vs_best: pd.DataFrame, alpha: float = ALPHA) -> dict:
    """``best`` = lowest-MAE model; ``vs_best`` = pairwise_vs(mae, best).

    "Best model = X" only if X beats every other model (lower mean MAE and Holm-adjusted p < alpha).
    Otherwise it is a tie: the tied set is X plus every model not significantly worse than X, and the
    simplest of them is preferred."""
    worse = vs_best[(vs_best["p_holm"] < alpha) & (vs_best["mean_mae_diff"] > 0)]
    if len(worse) == len(vs_best):
        return {"best_is_clear": True, "best": best, "tied": [best], "simplest": best,
                "sentence": f"Best model = {best}."}
    tied = [best] + [m for m in vs_best["model"] if m not in set(worse["model"])]
    pick = simplest(tied)
    return {"best_is_clear": False, "best": best, "tied": tied, "simplest": pick,
            "sentence": f"No model is significantly better than {best}; the simplest of the tied models is {pick}."}
