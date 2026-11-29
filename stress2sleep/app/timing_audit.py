"""E11 timing audit and E12 equivalence test (pre-specified in NEXT_STEPS.md before any number was seen).

E11 predicts the SAME night from wellness inputs reported on different days:
  A strict          day e-1 items (before the night)            -> SE of the night ending on the morning of day e
  B morning-after   day e items (after waking)                  -> same night
  C base-paper      days e-3..e items + the previous night's SE -> same night
B and C use information that arrives after the night: they are AUDIT models to measure how much timing matters and must
never be used to forecast. All three are scored on identical rows (nights for which every input set exists).

E12 is a TOST equivalence test of the ridge stress effect (the E5 estimate) with a participant-cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import comparison
from app.evaluation import participant_splits

ITEMS = ["fatigue", "mood", "readiness", "soreness", "stress"]   # sleep_quality and sleep_duration_h are never used
ALIGNMENTS = ["A", "B", "C"]
ALIGNMENT_NAMES = {"A": "A strict (day before)", "B": "B morning-after (day of)", "C": "C base-paper style (days e-3..e + previous SE)"}
KINDS = ["ridge", "random_forest"]
SEED = 20240601
N_BOOT = 2000


# ------------------------------------------------------------------------------------------------ data
def build_alignment_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per target night n (the night ending on the morning of day e) with the outcome ``y``, the personal baseline
    from the nights before n, and the input sets of alignments A, B and C. Calendar-correct lags (missing days stay NaN)."""
    parts = []
    for pid, g in daily.groupby("participant_id", sort=True):
        g = g.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.normalize()
        g = g.sort_values("date").set_index("date")
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
        out = pd.DataFrame(index=g.index)
        out["participant_id"] = pid
        out["y"] = g["se_prev"]                                   # SE of the night that ENDED on the morning of day e
        prev_se = g["se_prev"].shift(1)                           # the night before it (ended on the morning of day e-1)
        out["baseline"] = prev_se.expanding(min_periods=1).mean() # nights ending on or before the morning of day e-1
        for it in ITEMS:
            out[f"A_{it}"] = g[it].shift(1)
            out[f"B_{it}"] = g[it]
            for k in range(4):
                out[f"C_{it}_lag{k}"] = g[it].shift(k)
        out["C_prev_se"] = prev_se
        parts.append(out.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def alignment_columns(alignment: str) -> list[str]:
    if alignment == "A":
        return [f"A_{it}" for it in ITEMS]
    if alignment == "B":
        return [f"B_{it}" for it in ITEMS]
    if alignment == "C":
        return [f"C_{it}_lag{k}" for it in ITEMS for k in range(4)] + ["C_prev_se"]
    raise ValueError(alignment)


def common_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only nights where the outcome and ALL three input sets exist (no missing value), so every alignment is
    scored on identical rows."""
    cols = ["y"] + [c for a in ALIGNMENTS for c in alignment_columns(a)]
    return frame.dropna(subset=cols).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ models
def _estimator(kind: str):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))
    if kind == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1,
                                                   random_state=42))
    raise ValueError(kind)


def loso_predict(frame: pd.DataFrame, cols: list[str], kind: str, splits, importance_groups: dict | None = None,
                 n_repeats: int = 10, seed: int = 0) -> dict:
    """Leave-one-participant-out predictions of SE from ``cols`` + the personal baseline (anchored target: SE minus
    baseline; the baseline is the training mean when a night has no history). Optionally the out-of-fold permutation
    importance of groups of input columns: MAE increase when the group is shuffled among the held-out participant's rows."""
    y = frame["y"].to_numpy(float)
    base = frame["baseline"]
    pred = np.full(len(frame), np.nan)
    base_pred = np.full(len(frame), np.nan)
    perm_pred = {g: np.full((n_repeats, len(frame)), np.nan) for g in (importance_groups or {})}
    for fold, (tr, te) in enumerate(splits):
        train_mean = float(np.mean(y[tr]))
        b_tr, b_te = base.iloc[tr].fillna(train_mean).to_numpy(), base.iloc[te].fillna(train_mean).to_numpy()
        Xtr = frame[cols].iloc[tr].assign(_baseline=b_tr)
        Xte = frame[cols].iloc[te].assign(_baseline=b_te)
        est = _estimator(kind).fit(Xtr, y[tr] - b_tr)
        pred[te] = b_te + est.predict(Xte)
        base_pred[te] = b_te
        for gi, (g, gcols) in enumerate((importance_groups or {}).items()):
            rng = np.random.default_rng(seed + 1000 * fold + gi)
            for r in range(n_repeats):
                Xp = Xte.copy()
                Xp[gcols] = Xte[gcols].to_numpy()[rng.permutation(len(te))]
                perm_pred[g][r, te] = b_te + est.predict(Xp)
    out = {"pred": pred, "baseline_pred": base_pred}
    if importance_groups:
        mae0 = float(np.mean(np.abs(y - pred)))
        out["importance"] = {g: [float(np.mean(np.abs(y - perm_pred[g][r])) - mae0) for r in range(n_repeats)]
                             for g in perm_pred}
    return out


def per_participant(frame: pd.DataFrame, pred) -> pd.Series:
    err = np.abs(frame["y"].to_numpy(float) - np.asarray(pred, float))
    return pd.Series(err).groupby(frame["participant_id"].to_numpy()).mean()


# ------------------------------------------------------------------------------------------------ E11
def run_timing_audit(daily: pd.DataFrame, n_boot: int = N_BOOT, n_repeats: int = 10) -> dict:
    frame = common_rows(build_alignment_frame(daily))
    splits = participant_splits(frame)               # leave-one-participant-out on the common rows
    preds: dict[str, np.ndarray] = {}
    imp_rows = []
    for kind in KINDS:
        for a in ALIGNMENTS:
            groups = {it: [f"B_{it}"] for it in ITEMS} if a == "B" else None
            res = loso_predict(frame, alignment_columns(a), kind, splits, importance_groups=groups, n_repeats=n_repeats)
            preds[f"{kind}_{a}"] = res["pred"]
            if kind == "ridge" and a == "A":
                preds["personal_baseline"] = res["baseline_pred"]
            if "importance" in res:
                for it, vals in res["importance"].items():
                    imp_rows.append({"model": kind, "item": it, "mae_increase_mean": float(np.mean(vals)),
                                     "mae_increase_sd": float(np.std(vals)), "alignment": "B"})
    names = ["personal_baseline"] + [f"{k}_{a}" for k in KINDS for a in ALIGNMENTS]
    mae = pd.DataFrame({m: per_participant(frame, preds[m]) for m in names})
    y = frame["y"].to_numpy(float)
    rows = []
    for m in names:
        kind, al = ("baseline", "-") if m == "personal_baseline" else (m.rsplit("_", 1)[0], m.rsplit("_", 1)[1])
        rows.append({"model": m, "kind": kind, "alignment": al, "n_rows": int(len(frame)),
                     "n_participants": int(frame["participant_id"].nunique()),
                     "pooled_mae": float(np.mean(np.abs(y - preds[m]))), "mean_participant_mae": float(mae[m].mean()),
                     "pooled_r2": float(r2_score(y, preds[m]))})
    table = pd.DataFrame(rows)
    tests = []
    for kind in KINDS:
        sub = []
        for later in ["B", "C"]:
            a, b = f"{kind}_A", f"{kind}_{later}"
            ci = comparison.bootstrap_diff_ci(mae[[b, a]], a, n_boot=n_boot, seed=SEED).iloc[0]
            sub.append({"model": kind, "comparison": f"{later} vs A", "family": "primary" if kind == "ridge" else "secondary",
                        "mean_mae_diff": float((mae[b] - mae[a]).mean()), "ci_lo": float(ci["ci_lo"]),
                        "ci_hi": float(ci["ci_hi"]), "wilcoxon_p": comparison.wilcoxon_p(mae[b], mae[a])})
        adj = comparison.holm_adjust([r["wilcoxon_p"] for r in sub])
        for r, p in zip(sub, adj):
            r["p_holm"] = float(p)
        tests += sub
        sub = []
        for al in ALIGNMENTS:
            a, b = "personal_baseline", f"{kind}_{al}"
            ci = comparison.bootstrap_diff_ci(mae[[b, a]], a, n_boot=n_boot, seed=SEED).iloc[0]
            sub.append({"model": kind, "comparison": f"{al} vs personal baseline", "family": "reference",
                        "mean_mae_diff": float((mae[b] - mae[a]).mean()), "ci_lo": float(ci["ci_lo"]),
                        "ci_hi": float(ci["ci_hi"]), "wilcoxon_p": comparison.wilcoxon_p(mae[b], mae[a])})
        adj = comparison.holm_adjust([r["wilcoxon_p"] for r in sub])
        for r, p in zip(sub, adj):
            r["p_holm"] = float(p)
        tests += sub
    tests = pd.DataFrame(tests)
    verdict = h1_verdict(tests)
    oof = pd.concat([pd.DataFrame({"model": m, "participant_id": frame["participant_id"], "date": frame["date"],
                                   "se_next": frame["y"], "oof_pred": preds[m]}) for m in names], ignore_index=True)
    return {"frame": frame, "table": table, "tests": tests, "importance": pd.DataFrame(imp_rows), "per_participant_mae": mae,
            "oof": oof, "verdict": verdict}


def h1_verdict(tests: pd.DataFrame, alpha: float = 0.05) -> dict:
    """H1 supported only if at least one primary comparison (ridge, B vs A or C vs A) has Holm p < alpha and the later
    alignment has the lower mean per-participant MAE."""
    prim = tests[tests["family"] == "primary"]
    hit = prim[(prim["p_holm"] < alpha) & (prim["mean_mae_diff"] < 0)]
    worse = prim[(prim["p_holm"] < alpha) & (prim["mean_mae_diff"] > 0)]
    if len(hit):
        sentence = "H1 supported: " + ", ".join(hit["comparison"]) + " (lower MAE than the strict alignment, Holm p < 0.05)."
    elif len(worse):
        sentence = ("H1 not supported; the later alignment is significantly WORSE for " + ", ".join(worse["comparison"]) + ".")
    else:
        sentence = "H1 not supported: no later alignment is significantly better than the strict one (a tie)."
    return {"supported": bool(len(hit)), "sentence": sentence}


# ------------------------------------------------------------------------------------------------ E12
def cluster_bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap distribution of the pooled mean of ``values`` (NaN ignored) resampling whole groups."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    ok = ~np.isnan(values)
    ids = np.unique(groups)
    s = np.array([values[ok & (groups == g)].sum() for g in ids])
    n = np.array([(ok & (groups == g)).sum() for g in ids], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    return s[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1.0)


def tost_from_bootstrap(boot: np.ndarray, estimate: float, bound: float = 0.5, alpha: float = 0.05) -> dict:
    """Two one-sided tests against +-``bound`` from a bootstrap distribution: p_lower tests H0 effect <= -bound,
    p_upper tests H0 effect >= +bound ((1 + count) / (B + 1)); equivalence if both p < alpha, i.e. the (1 - 2 alpha) CI
    lies inside (-bound, +bound)."""
    b = len(boot)
    p_lower = (1 + int(np.sum(boot <= -bound))) / (b + 1)
    p_upper = (1 + int(np.sum(boot >= bound))) / (b + 1)
    lo, hi = float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))
    p = max(p_lower, p_upper)
    return {"estimate": float(estimate), "ci90_lo": lo, "ci90_hi": hi, "bound": bound, "p_lower": p_lower,
            "p_upper": p_upper, "p_tost": p, "equivalent": bool(p < alpha), "boot_sd": float(np.std(boot)),
            "n_boot": b}


def run_equivalence(real: pd.DataFrame, bound: float = 0.5, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """E12: the E5 estimate (ridge, stress_baseline, leave-one-participant-out, mean predicted SE gain if today's stress
    were one level lower over nights with stress >= 2) with a participant-cluster bootstrap and TOST at +-bound."""
    from app.evaluation import participant_cv
    cv = participant_cv(real, {"kind": "ridge"}, calibrate=False)
    gain = np.asarray(cv["gain"], float)
    stress = real["stress"].to_numpy(float)
    valid = (stress >= 2) & ~np.isnan(gain)
    vals = np.where(valid, gain, np.nan)
    est = float(np.nanmean(vals))
    boot = cluster_bootstrap_mean(vals, real["participant_id"].to_numpy(), n_boot, seed)
    res = tost_from_bootstrap(boot, est, bound)
    res.update({"n_nights": int(valid.sum()), "n_participants": int(real.loc[valid, "participant_id"].nunique()),
                "e5_estimate_metric": float(cv["metrics"]["est_gain_minus1"])})
    return res
