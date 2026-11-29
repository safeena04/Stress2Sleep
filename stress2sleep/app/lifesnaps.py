"""E14: LifeSnaps replication (approved rules in NEXT_STEPS.md, section "E14 (approved)").

Question: does the previous day's self-reported tension (SEMA TENSE/ANXIOUS answers made 09:00-20:59) help forecast the sleep efficiency of the
night ending on the morning of the next day, beyond the person's own baseline? Leakage-safe design as in E5/E6/E12: leave-one-participant-out, ridge and
random forest vs the personal baseline, within-person permutation test, TOST. Fitbit's stress score, night physiology and every other column are NOT inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import comparison
from app.evaluation import participant_splits
from app.timing_audit import cluster_bootstrap_mean, tost_from_bootstrap

SEMA_HOURS = (9, 20)            # answers made 09:00-20:59
MIN_TIB, MAX_TIB = 180, 960     # minutes in bed (minutesAsleep + minutesAwake)
SEED = 20240601
N_BOOT = 2000
N_PERM = 199
INPUTS = ["t1", "t3", "tdev"]
HELPERS = ["_o_sum", "_o_n", "_past_mean"]


# ------------------------------------------------------------------------------------------------ loading and cleaning
def load_raw(root: Path | str):
    root = Path(root)
    d = pd.read_csv(root / "daily_fitbit_sema_df_unprocessed.csv", index_col=0, low_memory=False)
    h = pd.read_csv(root / "hourly_fitbit_sema_df_unprocessed.csv", index_col=0, low_memory=False)
    d["date"] = pd.to_datetime(d["date"])
    h["date"] = pd.to_datetime(h["date"])
    return d, h


def dedupe_hourly(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rows that repeat (id, date, hour): keep the first in file order. Reports what was found."""
    key = ["id", "date", "hour"]
    dup_rows = h[h.duplicated(key, keep=False)]
    n_extra = int(h.duplicated(key).sum())
    g = dup_rows.groupby(key)
    identical = int(sum(len(x.drop_duplicates()) == 1 for _, x in g))
    sema_keys = int(sum(x["TENSE/ANXIOUS"].notna().any() for _, x in g))
    return h.drop_duplicates(key, keep="first").reset_index(drop=True), {
        "extra_rows_dropped": n_extra, "duplicated_keys": int(g.ngroups), "keys_identical_in_all_columns": identical,
        "keys_with_a_sema_answer": sema_keys}


def daily_tension(h: pd.DataFrame, hours: tuple[int, int] = SEMA_HOURS) -> pd.DataFrame:
    """Per participant-day: number of SEMA answers made in ``hours`` (inclusive), the share of them marking TENSE/ANXIOUS (0-1) and
    whether any does. An answer is an hourly row with a TENSE/ANXIOUS value."""
    a = h[h["TENSE/ANXIOUS"].notna() & h["hour"].between(hours[0], hours[1])]
    g = a.groupby(["id", "date"])["TENSE/ANXIOUS"]
    out = pd.DataFrame({"n_answers": g.size(), "share": g.mean(), "any": g.max()}).reset_index()
    return out


def outcome_table(d: pd.DataFrame, min_tib: float = MIN_TIB, max_tib: float = MAX_TIB) -> pd.DataFrame:
    """One row per participant-day with a sleep record: computed SE = 100 x asleep / (asleep + awake), Fitbit's sleep_efficiency, and
    the eligibility flag (time in bed within [min_tib, max_tib] and minutesAsleep > 0)."""
    s = d[["id", "date", "minutesAsleep", "minutesAwake", "sleep_efficiency"]].dropna(subset=["minutesAsleep", "minutesAwake"]).copy()
    s["tib"] = s["minutesAsleep"] + s["minutesAwake"]
    s["ok"] = (s["minutesAsleep"] > 0) & (s["tib"] >= min_tib) & (s["tib"] <= max_tib)
    s["se"] = np.where(s["ok"], 100.0 * s["minutesAsleep"] / s["tib"].where(s["tib"] > 0), np.nan)
    s["fitbit_se"] = np.where(s["ok"], s["sleep_efficiency"], np.nan)
    return s


def build_panel(d: pd.DataFrame, h: pd.DataFrame, hours: tuple[int, int] = SEMA_HOURS) -> pd.DataFrame:
    """Calendar-correct panel (every date between a participant's first and last daily row): eligible-night SE, Fitbit SE and the
    day's tension share / any / answer count. Days without a value stay NaN."""
    hc, _ = dedupe_hourly(h)
    ten = daily_tension(hc, hours)
    out = outcome_table(d)
    base = d[["id", "date"]].drop_duplicates()
    rng = base.groupby("id")["date"].agg(["min", "max"])
    rows = []
    for pid, r in rng.iterrows():
        rows.append(pd.DataFrame({"id": pid, "date": pd.date_range(r["min"], r["max"], freq="D")}))
    panel = pd.concat(rows, ignore_index=True)
    panel = panel.merge(out[["id", "date", "se", "fitbit_se", "tib"]], on=["id", "date"], how="left")
    panel = panel.merge(ten, on=["id", "date"], how="left")
    return panel


# ------------------------------------------------------------------------------------------------ features
def tension_features(t1, o_sum, o_n, past_mean):
    """t3 = mean of the available shares among the three input days; tdev = t1 minus the person's mean share before the input day."""
    t1 = np.asarray(t1, float)
    return (np.asarray(o_sum, float) + t1) / (np.asarray(o_n, float) + 1.0), t1 - np.asarray(past_mean, float)


def features_from_panel(panel: pd.DataFrame, alignment: str = "previous", tension: str = "share", outcome: str = "computed") -> pd.DataFrame:
    """One row per participant-day D (the night ending on the morning of D): outcome ``y``, the tension features and the personal baseline.
    alignment 'previous': tension of day D-1 (leakage-safe); 'same_day': tension of day D (audit, see NEXT_STEPS). The baseline is the mean
    of the eligible nights ending on or before day D-1 in both cases."""
    if alignment not in {"previous", "same_day"}:
        raise ValueError(alignment)
    parts = []
    for pid, g in panel.groupby("id", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        x = g[tension]
        y = g["se"] if outcome == "computed" else g["fitbit_se"]
        if alignment == "previous":
            t1, others, past = x.shift(1), pd.concat([x.shift(2), x.shift(3)], axis=1), x.shift(2)
        else:
            t1, others, past = x, pd.concat([x.shift(1), x.shift(2)], axis=1), x.shift(1)
        parts.append(pd.DataFrame({
            "participant_id": pid, "date": g["date"], "y": y, "t1": t1,
            "_o_sum": others.sum(axis=1, min_count=1).fillna(0.0), "_o_n": others.notna().sum(axis=1).astype(float),
            "_past_mean": past.expanding(min_periods=1).mean(), "baseline": y.shift(1).expanding(min_periods=1).mean()}))
    f = pd.concat(parts, ignore_index=True)
    f["t3"], f["tdev"] = tension_features(f["t1"], f["_o_sum"], f["_o_n"], f["_past_mean"])
    f["eligible"] = f["y"].notna() & f["t1"].notna()
    return f


def selection_steps(d: pd.DataFrame, panel: pd.DataFrame, feats: pd.DataFrame, min_nights=(20, 10)) -> pd.DataFrame:
    """Participants and nights remaining after each selection step (and what was lost)."""
    steps = [("all daily rows", d["id"].nunique(), len(d))]
    s = outcome_table(d)
    steps.append(("rows with a sleep record", s["id"].nunique(), len(s)))
    steps.append(("time in bed 180-960 min and minutesAsleep > 0", s.loc[s["ok"], "id"].nunique(), int(s["ok"].sum())))
    e = feats[feats["eligible"]]
    steps.append(("+ tension share on day D-1 (09:00-20:59 answers) = eligible nights", e["participant_id"].nunique(), len(e)))
    cnt = e.groupby("participant_id").size()
    for m in min_nights:
        keep = cnt[cnt >= m].index
        steps.append((f"participants with >= {m} eligible nights" + (" (primary analysis set)" if m == min_nights[0] else " (sensitivity)"),
                      len(keep), int(cnt[keep].sum())))
    out = pd.DataFrame(steps, columns=["step", "participants", "nights"])
    # loss relative to the previous step; both analysis-set rows (>= 20 and >= 10 nights) are measured against the eligible-nights step
    ref = [None, 0, 1, 2] + [3] * (len(out) - 4)
    out["participants_lost"] = [0 if r is None else int(out["participants"][r] - out["participants"][i]) for i, r in enumerate(ref)]
    out["nights_lost"] = [0 if r is None else int(out["nights"][r] - out["nights"][i]) for i, r in enumerate(ref)]
    return out


def analysis_frame(feats: pd.DataFrame, min_nights: int = 20) -> pd.DataFrame:
    e = feats[feats["eligible"]]
    cnt = e.groupby("participant_id").size()
    return e[e["participant_id"].isin(cnt[cnt >= min_nights].index)].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ models
def _estimator(kind: str):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))
    if kind == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=42))
    raise ValueError(kind)


def fit_predict(frame: pd.DataFrame, kind: str, splits) -> dict:
    """Leave-one-participant-out prediction of SE (anchored on the personal baseline) and, per held-out night, the effect
    pred(t1 = 0) - pred(t1 = 1) with t3 and tdev recomputed (positive = lower tension, better sleep)."""
    y = frame["y"].to_numpy(float)
    base = frame["baseline"]
    pred = np.full(len(frame), np.nan)
    base_pred = np.full(len(frame), np.nan)
    effect = np.full(len(frame), np.nan)
    for tr, te in splits:
        train_mean = float(np.mean(y[tr]))
        b_tr, b_te = base.iloc[tr].fillna(train_mean).to_numpy(), base.iloc[te].fillna(train_mean).to_numpy()
        Xtr = frame[INPUTS].iloc[tr].assign(_baseline=b_tr)
        est = _estimator(kind).fit(Xtr, y[tr] - b_tr)
        test = frame.iloc[te]
        pred[te] = b_te + est.predict(test[INPUTS].assign(_baseline=b_te))
        base_pred[te] = b_te
        eff = []
        for v in (0.0, 1.0):
            t3, tdev = tension_features(np.full(len(test), v), test["_o_sum"], test["_o_n"], test["_past_mean"])
            Xv = pd.DataFrame({"t1": v, "t3": t3, "tdev": tdev}, index=test.index).assign(_baseline=b_te)
            eff.append(est.predict(Xv))
        effect[te] = eff[0] - eff[1]
    return {"pred": pred, "baseline_pred": base_pred, "effect": effect}


def per_participant_mae(frame: pd.DataFrame, pred) -> pd.Series:
    err = np.abs(frame["y"].to_numpy(float) - np.asarray(pred, float))
    return pd.Series(err).groupby(frame["participant_id"].to_numpy()).mean()


def shuffled_within_participant(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle the person's tension features (t1 and its helper columns) together among the person's own nights, then recompute t3 and tdev."""
    out = frame.copy()
    cols = ["t1"] + HELPERS
    for _, idx in frame.groupby("participant_id").indices.items():
        perm = rng.permutation(idx)
        out.iloc[idx, [out.columns.get_loc(c) for c in cols]] = frame[cols].to_numpy()[perm]
    out["t3"], out["tdev"] = tension_features(out["t1"], out["_o_sum"], out["_o_n"], out["_past_mean"])
    return out


def permutation_test(frame: pd.DataFrame, splits, observed: float, n_perm: int = N_PERM, seed: int = 0) -> dict:
    """One-sided within-person permutation test of the ridge effect: p = (1 + count(null >= observed)) / (n_perm + 1)."""
    rng = np.random.default_rng(seed)
    null = np.array([float(np.nanmean(fit_predict(shuffled_within_participant(frame, rng), "ridge", splits)["effect"])) for _ in range(n_perm)])
    return {"observed": float(observed), "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "p_one_sided": float((1 + np.sum(null >= observed)) / (n_perm + 1)), "n_perm": int(n_perm)}


def h1_verdict(mae_ridge: pd.Series, mae_base: pd.Series, p: float, alpha: float = 0.05) -> dict:
    better = bool(p < alpha and mae_ridge.mean() < mae_base.mean())
    return {"supported": better, "sentence": ("H1 supported: ridge with the previous day's tension share has a lower MAE than the personal baseline "
                                              "(paired Wilcoxon p < 0.05)." if better else
                                              "H1 not supported: ridge with the previous day's tension share is not significantly better than the "
                                              "personal baseline (a tie; the simpler baseline is preferred).")}


def compare_to_baseline(frame: pd.DataFrame, res: dict, label: str, n_boot: int = N_BOOT) -> dict:
    mae = pd.DataFrame({"model": per_participant_mae(frame, res["pred"]), "baseline": per_participant_mae(frame, res["baseline_pred"])})
    ci = comparison.bootstrap_diff_ci(mae, "baseline", n_boot=n_boot, seed=SEED).iloc[0]
    y = frame["y"].to_numpy(float)
    return {"label": label, "n_participants": int(frame["participant_id"].nunique()), "n_nights": int(len(frame)),
            "pooled_mae_model": float(np.mean(np.abs(y - res["pred"]))), "pooled_mae_baseline": float(np.mean(np.abs(y - res["baseline_pred"]))),
            "mean_participant_mae_model": float(mae["model"].mean()), "mean_participant_mae_baseline": float(mae["baseline"].mean()),
            "mae_diff_model_minus_baseline": float((mae["model"] - mae["baseline"]).mean()), "ci_lo": float(ci["ci_lo"]), "ci_hi": float(ci["ci_hi"]),
            "wilcoxon_p": float(comparison.wilcoxon_p(mae["model"], mae["baseline"])), "_mae": mae}


def effect_tost(frame: pd.DataFrame, effect: np.ndarray, bound: float, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    vals = np.asarray(effect, float)
    est = float(np.nanmean(vals))
    boot = cluster_bootstrap_mean(vals, frame["participant_id"].to_numpy(), n_boot, seed)
    r = tost_from_bootstrap(boot, est, bound)
    r["n_nights"] = int(np.sum(~np.isnan(vals)))
    r["n_participants"] = int(frame["participant_id"].nunique())
    return r


def run_variant(feats: pd.DataFrame, label: str, min_nights: int, bound: float, n_boot: int = N_BOOT) -> dict:
    """Ridge vs baseline and the effect with its TOST on one analysis set (no random forest, no permutation test)."""
    fr = analysis_frame(feats, min_nights)
    splits = participant_splits(fr)
    res = fit_predict(fr, "ridge", splits)
    cmp_ = compare_to_baseline(fr, res, label, n_boot)
    tost = effect_tost(fr, res["effect"], bound, n_boot)
    return {"cmp": cmp_, "tost": tost, "frame": fr, "res": res}


def run_primary(feats: pd.DataFrame, bound: float, n_perm: int = N_PERM, n_boot: int = N_BOOT, min_nights: int = 20) -> dict:
    fr = analysis_frame(feats, min_nights)
    splits = participant_splits(fr)
    ridge = fit_predict(fr, "ridge", splits)
    rf = fit_predict(fr, "random_forest", splits)
    c_r, c_f = compare_to_baseline(fr, ridge, "ridge", n_boot), compare_to_baseline(fr, rf, "random_forest", n_boot)
    perm = permutation_test(fr, splits, float(np.nanmean(ridge["effect"])), n_perm)
    holm = comparison.holm_adjust([c_f["wilcoxon_p"], perm["p_one_sided"]])
    tost = effect_tost(fr, ridge["effect"], bound, n_boot)
    verdict = h1_verdict(c_r["_mae"]["model"], c_r["_mae"]["baseline"], c_r["wilcoxon_p"])
    oof = pd.concat([pd.DataFrame({"model": m, "participant_id": fr["participant_id"], "date": fr["date"], "y": fr["y"], "pred": p})
                     for m, p in [("personal_baseline", ridge["baseline_pred"]), ("ridge", ridge["pred"]), ("random_forest", rf["pred"])]],
                    ignore_index=True)
    return {"frame": fr, "ridge": ridge, "rf": rf, "cmp_ridge": c_r, "cmp_rf": c_f, "perm": perm, "holm": holm, "tost": tost,
            "verdict": verdict, "oof": oof, "bound": bound}


def fold_effect(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The ridge effect pred(t1 = 0) - pred(t1 = 1) of ``test`` for a model fitted on ``train`` (one leave-one-participant-out fold, same arithmetic as
    ``fit_predict``). Used by the post-hoc refit bootstrap."""
    y = train["y"].to_numpy(float)
    train_mean = float(np.mean(y))
    b_tr = train["baseline"].fillna(train_mean).to_numpy()
    b_te = test["baseline"].fillna(train_mean).to_numpy()
    est = _estimator("ridge").fit(train[INPUTS].assign(_baseline=b_tr), y - b_tr)
    eff = []
    for v in (0.0, 1.0):
        t3, tdev = tension_features(np.full(len(test), v), test["_o_sum"], test["_o_n"], test["_past_mean"])
        Xv = pd.DataFrame({"t1": v, "t3": t3, "tdev": tdev}, index=test.index).assign(_baseline=b_te)
        eff.append(est.predict(Xv))
    return eff[0] - eff[1]
