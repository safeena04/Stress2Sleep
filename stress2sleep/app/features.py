"""Leakage-safe feature engineering.

Input: the canonical daily table (participant_id, date, stress, [mood, fatigue,
soreness, readiness], se_prev, se_next). Every feature for day d uses only
information available by the evening of day d. ``se_next`` (tonight's SE) is
the target and is never used as an input.

Stress features are all non-decreasing in TODAY's stress. Together with a
monotonic (-1) constraint on each of them, that guarantees the model's
prediction can never rise when today's stress rises.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app import config

STRESS_FEATURES = [
    "stress",           # today, 1 (very relaxed) .. 5 (highly stressed)
    "stress_roll3",     # mean of the last 3 days including today
    "stress_delta",     # today minus yesterday
    "stress_dev",       # today minus the person's own past average (days < d)
    "stress_z",         # stress_dev / the person's own past SD
    "stress_streak",    # consecutive days with stress >= HIGH_STRESS_LEVEL, ending today
]
LAG_FEATURES = ["stress_lag1"]  # yesterday's stress; not driven by today's value
BASELINE_FEATURES = ["se_baseline"]  # the person's mean SE over past nights only
# Alternative baselines; S2SModel picks one via baseline_mode (not part of any feature set directly).
BASELINE_VARIANTS = ["se_baseline_ewm", "se_n_past"]
CONTEXT_FEATURES = ["se_prev", "se_prev_roll3", "mood", "fatigue", "soreness", "readiness", "is_weekend"]

FEATURE_SETS = {
    # Stress only: can the model forecast SE from stress alone?
    "stress_only": STRESS_FEATURES + LAG_FEATURES,
    # Stress + the person's own SE baseline (past nights): our main model.
    "stress_baseline": STRESS_FEATURES + LAG_FEATURES + BASELINE_FEATURES,
    # Everything available before bedtime (ablation / upper bound).
    "full": STRESS_FEATURES + LAG_FEATURES + BASELINE_FEATURES + CONTEXT_FEATURES,
}

# Private helper columns that let what-if analysis recompute stress features
# for a different value of today's stress without touching other days.
_HELPERS = ["_roll3_sum_others", "_roll3_n", "_past_mean", "_past_std", "_prev_streak"]


def monotonic_constraints(feature_names: list[str]) -> list[int]:
    return [-1 if f in STRESS_FEATURES else 0 for f in feature_names]


def _per_participant(g: pd.DataFrame, halflife: float) -> pd.DataFrame:
    g = g.sort_values("date").set_index("date")
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    g = g.reindex(full_idx)  # calendar-correct lags; missing days stay NaN
    g.index.name = "date"
    s = g["stress"]

    g["stress_lag1"] = s.shift(1)
    lag2 = s.shift(2)
    others = pd.concat([g["stress_lag1"], lag2], axis=1)
    g["_roll3_sum_others"] = others.sum(axis=1, min_count=1).fillna(0.0)
    g["_roll3_n"] = others.notna().sum(axis=1)

    past = s.shift(1)
    g["_past_mean"] = past.expanding(min_periods=1).mean()
    g["_past_std"] = past.expanding(min_periods=3).std()

    high = (s >= config.HIGH_STRESS_LEVEL).astype(float).where(s.notna())
    streak = np.zeros(len(g))
    run = 0
    for i, v in enumerate(high.to_numpy()):
        run = run + 1 if v == 1.0 else 0
        streak[i] = run
    g["_prev_streak"] = pd.Series(streak, index=g.index).shift(1).fillna(0.0)

    if "se_prev" in g:
        sp = g["se_prev"]
        g["se_prev_roll3"] = sp.rolling(3, min_periods=1).mean()
        # Baseline from nights that ended on or before the morning of day d.
        g["se_baseline"] = sp.expanding(min_periods=1).mean()
        # Recency-weighted baseline: half-life counted in calendar days (unlogged days are NaN
        # rows, so they age the weights). Uses the same past-only series, so no shift is needed.
        g["se_baseline_ewm"] = sp.ewm(halflife=halflife, min_periods=1).mean()
        g["se_n_past"] = sp.expanding(min_periods=1).count().fillna(0.0)
    else:
        g["se_prev"] = np.nan
        g["se_prev_roll3"] = np.nan
        g["se_baseline"] = np.nan
        g["se_baseline_ewm"] = np.nan
        g["se_n_past"] = 0.0

    # A night counts as weekend if it starts on Friday or Saturday evening.
    g["is_weekend"] = (g.index.day_of_week >= 4) & (g.index.day_of_week <= 5)
    g["is_weekend"] = g["is_weekend"].astype(float)
    g["participant_id"] = g["participant_id"].ffill().bfill()
    g = g[s.notna() | g.get("se_next", pd.Series(index=g.index, dtype=float)).notna()]
    return g.reset_index()


def apply_today_stress(df: pd.DataFrame, new_stress) -> pd.DataFrame:
    """Recompute the stress features for a different value of TODAY's stress.

    ``new_stress`` is a scalar or an array aligned with ``df``. Yesterday and
    earlier are unchanged, which is exactly the what-if question
    "what if I were less stressed today?".
    """
    out = df.copy()
    s = np.broadcast_to(np.asarray(new_stress, dtype=float), (len(out),)).copy()
    out["stress"] = s
    out["stress_roll3"] = (out["_roll3_sum_others"] + s) / (out["_roll3_n"] + 1)
    out["stress_delta"] = s - out["stress_lag1"]
    out["stress_dev"] = s - out["_past_mean"]
    out["stress_z"] = out["stress_dev"] / out["_past_std"].where(out["_past_std"] > 0)
    out["stress_streak"] = np.where(s >= config.HIGH_STRESS_LEVEL, out["_prev_streak"] + 1, 0.0)
    return out


def build_features(daily: pd.DataFrame, baseline_halflife: float | None = None) -> pd.DataFrame:
    """Return one row per participant-day with all features, helpers and target.

    ``baseline_halflife`` (days) sets ``se_baseline_ewm``; default ``config.BASELINE_HALFLIFE_DAYS``."""
    halflife = config.BASELINE_HALFLIFE_DAYS if baseline_halflife is None else float(baseline_halflife)
    needed = {"participant_id", "date", "stress"}
    missing = needed - set(daily.columns)
    if missing:
        raise ValueError(f"daily table is missing columns: {missing}")
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for c in ["mood", "fatigue", "soreness", "readiness", "se_prev", "se_next"]:
        if c not in df:
            df[c] = np.nan
    parts = [_per_participant(g, halflife) for _, g in df.groupby("participant_id", sort=True)]
    feats = pd.concat(parts, ignore_index=True)
    feats = apply_today_stress(feats, feats["stress"].to_numpy())
    cols = ["participant_id", "date"] + FEATURE_SETS["full"] + BASELINE_VARIANTS + _HELPERS + ["se_next"]
    extra = [c for c in feats.columns if c.startswith("true_")]  # synthetic ground truth only
    return feats[cols + extra]


def labelled(feats: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training/evaluation: today's stress and tonight's SE known."""
    return feats.dropna(subset=["stress", "se_next"]).reset_index(drop=True)
