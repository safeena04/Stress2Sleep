"""Participant-held-out and temporal evaluation, with the project's own
metrics: monotonicity violation rate and stress-effect recovery."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from app import config
from app.features import apply_today_stress
from app.modeling import STRESS_LEVELS, S2SModel


def _safe(fn, *a):
    try:
        v = float(fn(*a))
        return None if np.isnan(v) else v
    except ValueError:
        return None


def regression_metrics(y, p, lo=None, hi=None, prob_poor=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    poor = (y < config.SE_GOOD_THRESHOLD).astype(int)
    out = {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2": float(r2_score(y, p)),
        "spearman": _safe(lambda a, b: spearmanr(a, b).statistic, y, p),
        "poor_rate": float(poor.mean()),
    }
    if poor.min() != poor.max():
        score = prob_poor if prob_poor is not None and not np.isnan(prob_poor).all() else -p
        out["auroc_poor"] = _safe(roc_auc_score, poor, score)
        out["bal_acc_poor"] = float(balanced_accuracy_score(poor, (p < config.SE_GOOD_THRESHOLD).astype(int)))
    if lo is not None:
        out["coverage90"] = float(np.mean((y >= lo) & (y <= hi)))
        out["interval_width"] = float(np.mean(hi - lo))
    return out


def monotonicity_violation_rate(curves: np.ndarray, tol: float = 0.05) -> float:
    """Share of rows where predicted SE RISES by > tol pp as today's stress goes up one level."""
    rises = np.diff(curves, axis=1) > tol
    return float(rises.any(axis=1).mean())


def gain_if_stress_minus1(model: S2SModel, df: pd.DataFrame) -> np.ndarray:
    """Predicted SE gain (pp) if today's stress were one level lower; NaN when stress < 2."""
    s = df["stress"].to_numpy(dtype=float)
    gain = model.predict(apply_today_stress(df, np.maximum(s - 1, 1))) - model.predict(df)
    return np.where(s >= 2, gain, np.nan)


def effect_metrics(est_all: np.ndarray, stress: np.ndarray, truth: np.ndarray | None = None) -> dict:
    """Estimated SE gain if today's stress were one level lower, vs. ground truth if known."""
    ok = (stress >= 2) & ~np.isnan(est_all)
    est = est_all[ok]
    out = {"est_gain_minus1": float(np.mean(est)) if len(est) else None}
    if truth is not None:
        t = truth[ok]
        good = ~np.isnan(t)
        if good.any():
            out["true_gain_minus1"] = float(np.mean(t[good]))
            out["effect_abs_error"] = abs(out["est_gain_minus1"] - out["true_gain_minus1"])
            if good.sum() > 2 and np.std(est[good]) > 0 and np.std(t[good]) > 0:
                out["effect_row_corr"] = float(np.corrcoef(est[good], t[good])[0, 1])
    return out


def participant_splits(data: pd.DataFrame, max_folds: int | None = None) -> list:
    """Participant-held-out (train_idx, test_idx) pairs. Default (``max_folds=None``) is true
    leave-one-participant-out: one fold per participant. An explicit ``max_folds`` caps the fold count
    (grouped K-fold); only the E3 sample-size sweep does this."""
    groups = data["participant_id"].to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = n_groups if max_folds is None else min(max_folds, n_groups)
    return list(GroupKFold(n_splits=n_splits).split(data, groups=groups))


def participant_cv(data: pd.DataFrame, model_kwargs: dict, max_folds: int | None = None,
                   augment_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
                   calibrate: bool = True, train_only_extra: bool = False,
                   splits: list | None = None) -> dict:
    """Participant-held-out evaluation: leave-one-participant-out by default (``max_folds=None``),
    otherwise grouped K-fold with at most ``max_folds`` folds.

    ``augment_fn(train_fold)`` returns extra training rows (e.g. synthetic data
    calibrated on that fold only); they never reach a test fold. With
    ``train_only_extra`` the model is trained on the extra rows alone
    (train-synthetic-test-real, TSTR).

    ``splits`` is an optional prebuilt list of (train_idx, test_idx) pairs (positional indices into
    ``data``); pass the same list to every model so all models are compared on identical folds."""
    if splits is None:
        splits = participant_splits(data, max_folds)
    n = len(data)
    pred, lo, hi, pp = (np.full(n, np.nan) for _ in range(4))
    curves = np.full((n, len(STRESS_LEVELS)), np.nan)
    gain = np.full(n, np.nan)
    fold_r2 = []
    fold_info = []  # per-fold model details (mixed-effects random-effect spread, ensemble weights)
    for tr, te in splits:
        train = data.iloc[tr]
        if augment_fn is not None:
            extra = augment_fn(train)
            train = extra if train_only_extra else pd.concat([train, extra], ignore_index=True)
        m = S2SModel(**model_kwargs).fit(train, calibrate=calibrate)
        test = data.iloc[te]
        if calibrate:
            pred[te], lo[te], hi[te] = m.predict_interval(test)
            pp[te] = m.prob_poor(test)
        else:
            pred[te] = m.predict(test)
        curves[te] = m.what_if(test)
        gain[te] = gain_if_stress_minus1(m, test)
        info = {k: v for k, v in m.summary().items()
                if k in {"mixed_re_structure", "mixed_re_summary", "ensemble_weights"}}
        fold_info.append({"held_out": sorted(set(test["participant_id"])), **info})
        fold_r2.append(r2_score(test["se_next"], pred[te]) if len(te) > 1 else np.nan)
    if calibrate and model_kwargs.get("kind") not in {"population_mean"}:
        res = regression_metrics(data["se_next"], pred, lo, hi, pp)
    elif calibrate:  # constant predictor: interval OK, ranking metrics meaningless
        res = regression_metrics(data["se_next"], pred, lo, hi, None)
        res.pop("auroc_poor", None)
    else:
        res = regression_metrics(data["se_next"], pred)
    res["fold_r2_mean"] = float(np.nanmean(fold_r2))
    res["n_folds"] = len(splits)
    res["monotonicity_violation_rate"] = monotonicity_violation_rate(curves)
    truth = data["true_gain_minus1"].to_numpy() if "true_gain_minus1" in data else None
    res.update(effect_metrics(gain, data["stress"].to_numpy(dtype=float), truth))
    return {"metrics": res, "pred": pred, "curves": curves, "gain": gain, "fold_info": fold_info}


def temporal_split(data: pd.DataFrame, model_kwargs: dict, train_frac: float = 0.7) -> dict:
    """Per participant: first 70% of labelled days train, last 30% test."""
    data = data.sort_values(["participant_id", "date"]).reset_index(drop=True)
    rank = data.groupby("participant_id").cumcount()
    size = data.groupby("participant_id")["date"].transform("size")
    is_train = rank < (size * train_frac)
    m = S2SModel(**model_kwargs).fit(data[is_train])
    test = data[~is_train]
    p, lo, hi = m.predict_interval(test)
    res = regression_metrics(test["se_next"], p, lo, hi, m.prob_poor(test))
    res["monotonicity_violation_rate"] = monotonicity_violation_rate(m.what_if(test))
    return {"metrics": res}


def block_permutation_importance(model: S2SModel, data: pd.DataFrame, blocks: dict[str, list[str]],
                                 n_repeats: int = 10, seed: int = 0) -> dict:
    """MAE increase when a block of features is shuffled together (rows permuted
    jointly, so correlated features inside a block cannot cover for each other)."""
    rng = np.random.default_rng(seed)
    y = data["se_next"].to_numpy()
    base = mean_absolute_error(y, model.predict(data))
    out = {}
    for name, cols in blocks.items():
        cols = [c for c in cols if c in model.features]
        if not cols:
            continue
        deltas = []
        for _ in range(n_repeats):
            shuffled = data.copy()
            perm = rng.permutation(len(data))
            shuffled[cols] = data[cols].to_numpy()[perm]
            deltas.append(mean_absolute_error(y, model.predict(shuffled)) - base)
        out[name] = {"mae_increase": float(np.mean(deltas)), "sd": float(np.std(deltas))}
    return out


def stress_permutation_test(data: pd.DataFrame, model_kwargs: dict, n_perm: int = 19,
                            max_folds: int | None = None, seed: int = 0) -> dict:
    """Is the estimated stress effect larger than what the pipeline reports when
    stress carries no information?

    Null datasets shuffle each participant's stress-feature rows among that
    participant's own days (all stress columns move together, so each row stays
    internally consistent and every person keeps their own stress distribution),
    which breaks the stress -> tonight's-SE link. A monotone model reports a
    positive "effect" even on such data, so its raw what-if gain must be judged
    against this null distribution rather than against zero.
    """
    from app.features import LAG_FEATURES, STRESS_FEATURES, _HELPERS

    cols = ["stress"] + [c for c in STRESS_FEATURES + LAG_FEATURES + _HELPERS if c != "stress"]
    obs = participant_cv(data, model_kwargs, max_folds=max_folds, calibrate=False)["metrics"]["est_gain_minus1"]
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        shuffled = data.copy()
        for _, idx in data.groupby("participant_id").indices.items():
            perm = rng.permutation(idx)
            shuffled.loc[shuffled.index[idx], cols] = data[cols].to_numpy()[perm]
        if "true_gain_minus1" in shuffled:
            shuffled = shuffled.drop(columns=["true_gain_minus1"])
        null.append(participant_cv(shuffled, model_kwargs, max_folds=max_folds, calibrate=False)
                    ["metrics"]["est_gain_minus1"])
    null = np.array(null)
    return {
        "observed_gain": float(obs),
        "null_mean_gain": float(null.mean()),
        "null_sd_gain": float(null.std()),
        "excess_gain": float(obs - null.mean()),
        "p_value": float((1 + np.sum(null >= obs)) / (n_perm + 1)),
        "n_perm": n_perm,
    }
