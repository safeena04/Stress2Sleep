"""Physiology-informed synthetic data: a structural causal model (SCM).

Causal chain simulated for each participant i and day t::

    chronic stress mu_i ─┐
    today's stress s_t ──┼─> arousal_t ─> wake share (latency + WASO) ─> SE_t
    yesterday's s_{t-1} ─┘        ^
                                 night noise (AR(1))

* Stress follows a person-specific mean, an AR(1) day-to-day process and a
  weekday bump, and is reported on the 1..5 scale (5 = highly stressed).
* Arousal multiplies the person's baseline wake share, so SE stays in a
  plausible range and people with poorer baseline sleep are hurt more.
* Because every noise term is stored, the TRUE counterfactual effect of
  lowering today's stress by one level can be computed exactly for each row
  (``true_gain_minus1``). That ground truth is what lets us test whether a
  model and its explanations recover the real effect, and whether they stay
  silent when there is no effect (``effect_scale = 0``).

Defaults are assumptions, not literature estimates; ``calibrate_from_real``
replaces the marginal parameters with values measured on real data, and the
effect size is swept in the experiments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class SCMConfig:
    n_participants: int = 16
    n_days: int = 150
    effect_scale: float = 1.0       # 0 = null control (stress has no effect)
    effect_shape: str = "linear"    # "linear" or "threshold" (only above-normal stress hurts)
    beta_within: float = 0.15       # arousal per level of stress above one's own mean
    beta_between: float = 0.10      # arousal per level of chronic stress above population mean
    beta_carry: float = 0.05        # arousal per level of yesterday's deviation
    stress_pop_mean: float = 2.9
    stress_person_sd: float = 0.45
    stress_within_sd: float = 0.80
    stress_ar: float = 0.55
    weekday_bump: float = 0.25
    se_pop_mean: float = 90.0
    se_person_sd: float = 3.0
    night_noise_sd: float = 0.30
    night_ar: float = 0.25
    tib_mean: float = 470.0
    tib_sd: float = 40.0
    weekend_tib_bonus: float = 30.0
    latency_share: float = 0.30
    missing_day_rate: float = 0.12
    missing_night_rate: float = 0.08
    start_date: str = "2019-11-01"
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _shape(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "linear":
        return x
    if kind == "threshold":
        return np.maximum(x, 0.0)
    raise ValueError(f"unknown effect_shape {kind!r}")


def _arousal(cfg: SCMConfig, s, s_prev, mu, eta):
    dev = _shape(s - mu, cfg.effect_shape)
    dev_prev = np.where(np.isnan(s_prev), 0.0, _shape(np.nan_to_num(s_prev - mu), cfg.effect_shape))
    effect = (
        cfg.beta_within * dev
        + cfg.beta_between * (mu - cfg.stress_pop_mean)
        + cfg.beta_carry * dev_prev
    )
    return cfg.effect_scale * effect + eta


def _se_from_arousal(w0, arousal):
    wake_share = np.clip(w0 * np.exp(arousal), 0.005, 0.5)
    return 100.0 * (1.0 - wake_share), wake_share


def generate(cfg: SCMConfig | None = None, prefix: str = "s") -> pd.DataFrame:
    """Return a canonical daily table (same columns as the PMData loader) plus
    ground-truth columns prefixed ``true_``."""
    cfg = cfg or SCMConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    dow = dates.day_of_week.to_numpy()
    weekday = np.where(dow <= 3, cfg.weekday_bump, -cfg.weekday_bump)
    weekend_night = (dow >= 4) & (dow <= 5)
    frames = []
    innov_s = cfg.stress_within_sd * np.sqrt(1 - cfg.stress_ar**2)
    innov_n = cfg.night_noise_sd * np.sqrt(1 - cfg.night_ar**2)

    for i in range(cfg.n_participants):
        mu = float(np.clip(rng.normal(cfg.stress_pop_mean, cfg.stress_person_sd), 1.5, 4.5))
        se0 = float(np.clip(rng.normal(cfg.se_pop_mean, cfg.se_person_sd), 70.0, 97.0))
        w0 = 1.0 - se0 / 100.0

        z = np.zeros(cfg.n_days)
        eta = np.zeros(cfg.n_days)
        z[0] = rng.normal(0, cfg.stress_within_sd)
        eta[0] = rng.normal(0, cfg.night_noise_sd)
        for t in range(1, cfg.n_days):
            z[t] = cfg.stress_ar * z[t - 1] + rng.normal(0, innov_s)
            eta[t] = cfg.night_ar * eta[t - 1] + rng.normal(0, innov_n)
        stress = np.clip(np.rint(mu + z + weekday), 1, 5)
        stress_prev = np.concatenate([[np.nan], stress[:-1]])

        arousal = _arousal(cfg, stress, stress_prev, mu, eta)
        se, wake_share = _se_from_arousal(w0, arousal)
        # Exact counterfactual: same person, same night noise, today's stress one level lower.
        s_cf = np.maximum(stress - 1, 1)
        se_cf, _ = _se_from_arousal(w0, _arousal(cfg, s_cf, stress_prev, mu, eta))
        true_gain = np.where(stress >= 2, se_cf - se, np.nan)

        tib = rng.normal(cfg.tib_mean, cfg.tib_sd, cfg.n_days) + cfg.weekend_tib_bonus * weekend_night
        wake_min = tib * wake_share

        dev = stress - mu
        mood = np.clip(np.rint(3.2 - 0.45 * dev + rng.normal(0, 0.6, cfg.n_days)), 1, 5)
        se_prev = np.concatenate([[np.nan], se[:-1]])
        fatigue = np.clip(
            np.rint(3.0 + 0.08 * np.nan_to_num(se_prev - se0) - 0.2 * dev + rng.normal(0, 0.6, cfg.n_days)), 1, 5
        )
        soreness = np.clip(np.rint(rng.normal(3.0, 0.7, cfg.n_days)), 1, 5)
        readiness = np.clip(
            np.rint(5 + 0.8 * (mood - 3) + 0.5 * (fatigue - 3) + rng.normal(0, 1.2, cfg.n_days)), 0, 10
        )

        df = pd.DataFrame(
            {
                "participant_id": f"{prefix}{i + 1:02d}",
                "date": dates,
                "stress": stress,
                "mood": mood,
                "fatigue": fatigue,
                "soreness": soreness,
                "readiness": readiness,
                "se_next": se,
                "time_in_bed": tib,
                "sleep_latency_min": cfg.latency_share * wake_min,
                "waso_min": (1 - cfg.latency_share) * wake_min,
                "true_gain_minus1": true_gain,
            }
        )
        # Missingness: unlogged days (no wellness) and unrecorded nights (no SE).
        miss_day = rng.random(cfg.n_days) < cfg.missing_day_rate
        df.loc[miss_day, ["stress", "mood", "fatigue", "soreness", "readiness", "true_gain_minus1"]] = np.nan
        miss_night = rng.random(cfg.n_days) < cfg.missing_night_rate
        df.loc[miss_night, ["se_next", "time_in_bed", "sleep_latency_min", "waso_min"]] = np.nan
        df["se_prev"] = df["se_next"].shift(1)
        frames.append(df)

    cols = ["participant_id", "date", "stress", "mood", "fatigue", "soreness", "readiness",
            "se_prev", "se_next", "time_in_bed", "sleep_latency_min", "waso_min", "true_gain_minus1"]
    return pd.concat(frames, ignore_index=True)[cols]


def estimate_within_slope(daily: pd.DataFrame) -> float:
    """Within-person OLS slope of tonight's SE on today's stress (pp per level)."""
    d = daily.dropna(subset=["stress", "se_next"]).copy()
    if len(d) < 10:
        return 0.0
    d["s_c"] = d["stress"] - d.groupby("participant_id")["stress"].transform("mean")
    d["y_c"] = d["se_next"] - d.groupby("participant_id")["se_next"].transform("mean")
    var = float((d["s_c"] ** 2).sum())
    return float((d["s_c"] * d["y_c"]).sum() / var) if var > 0 else 0.0


def calibrate_from_real(daily: pd.DataFrame, base: SCMConfig | None = None) -> SCMConfig:
    """Fit the SCM's marginal parameters to a real (training) table.

    The stress -> SE effect is set from the within-person slope, clipped so
    stress can never improve sleep (the physiology prior). Use only TRAINING
    participants here, never the test fold.
    """
    base = base or SCMConfig()
    d = daily.dropna(subset=["stress"]).copy()
    pm = d.groupby("participant_id")["stress"].mean()
    within = d["stress"] - d.groupby("participant_id")["stress"].transform("mean")
    lag = d.groupby("participant_id")["stress"].shift(1)
    lag_c = lag - d.groupby("participant_id")["stress"].transform("mean")
    ok = lag_c.notna()
    ar = float(np.corrcoef(within[ok], lag_c[ok])[0, 1]) if ok.sum() > 10 else base.stress_ar

    lab = daily.dropna(subset=["se_next"])
    se_pm = lab.groupby("participant_id")["se_next"].mean()
    se_within_sd = float((lab["se_next"] - lab.groupby("participant_id")["se_next"].transform("mean")).std())
    se_pop = float(se_pm.mean())
    wake = max(100.0 - se_pop, 1.0)
    slope = estimate_within_slope(daily)  # pp SE per stress level (expected <= 0)
    beta_w = max(-slope, 0.0) / wake

    return replace(
        base,
        n_participants=int(daily["participant_id"].nunique()),
        n_days=int(daily.groupby("participant_id").size().median()),
        stress_pop_mean=float(pm.mean()),
        stress_person_sd=float(pm.std()) if len(pm) > 1 else base.stress_person_sd,
        stress_within_sd=float(within.std()),
        stress_ar=float(np.clip(ar, 0.0, 0.95)),
        se_pop_mean=se_pop,
        se_person_sd=float(se_pm.std()) if len(se_pm) > 1 else base.se_person_sd,
        night_noise_sd=float(np.clip(se_within_sd / wake, 0.05, 1.5)),
        beta_within=beta_w,
        beta_between=0.0,
        beta_carry=0.0,
        effect_shape="linear",
        effect_scale=1.0,
    )
