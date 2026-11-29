"""E14 step 0: calibrated power simulation for the LifeSnaps design (run BEFORE any model; marginals only).

The generator is calibrated on the marginal distribution of the tension share and, separately, on the marginal distribution of SE (person means,
within-person SD, lag-1 autocorrelation); no quantity that involves tension and SE together is used. The simulated studies go through the same
feature code, folds, ridge and permutation test as the real analysis.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from app import lifesnaps as L
from app.evaluation import participant_splits
from app.followups import wilson_ci

SEED = 20240601
BETA_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
N_SIMS = 40
N_PERM_POWER = 99
POWER_TARGET = 0.80
BETA_MAX = 16.0


def _lag1(series_by_person: list[np.ndarray]) -> float:
    """Pooled within-person lag-1 autocorrelation of consecutive observations."""
    a, b = [], []
    for s in series_by_person:
        s = np.asarray(s, float)
        ok = ~np.isnan(s[1:]) & ~np.isnan(s[:-1])
        if ok.sum() >= 3:
            m = np.nanmean(s)
            a.append(s[1:][ok] - m)
            b.append(s[:-1][ok] - m)
    a, b = np.concatenate(a), np.concatenate(b)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def calibrate(panel: pd.DataFrame, analysis: pd.DataFrame) -> dict:
    """Marginal summaries from the real data of the primary analysis set. ``analysis`` = eligible nights of the analysis set."""
    ids = analysis["participant_id"].unique()
    cnt = analysis.groupby("participant_id").size().loc[ids]
    p = panel[panel["id"].isin(ids)].sort_values(["id", "date"])
    share_series = [g["share"].to_numpy() for _, g in p.groupby("id")]
    se_series = [g["se"].to_numpy() for _, g in p.groupby("id")]
    person_share = np.array([np.nanmean(s) for s in share_series if np.isfinite(s).any()])
    person_se = np.array([np.nanmean(s) for s in se_series if np.isfinite(s).any()])
    within_se = np.concatenate([s[np.isfinite(s)] - np.nanmean(s) for s in se_series])
    within_share = np.concatenate([s[np.isfinite(s)] - np.nanmean(s) for s in share_series if np.isfinite(s).any()])
    n_answers = p["n_answers"].dropna().astype(int).value_counts(normalize=True).sort_index()
    return {"night_counts": cnt.to_numpy(int), "person_share": person_share, "n_answer_probs": n_answers.to_dict(),
            "share_lag1": _lag1(share_series), "share_within_sd": float(within_share.std()),
            "se_mean": float(person_se.mean()), "se_between_sd": float(person_se.std(ddof=1)),
            "se_within_sd": float(within_se.std()), "se_lag1": _lag1(se_series), "n_participants": int(len(ids))}


def _simulate_share(n: int, p: float, rho: float, kappa: float, answer_probs: dict, rng) -> np.ndarray:
    z = np.zeros(n)
    z[0] = rng.normal()
    for t in range(1, n):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    logit = np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    q = 1 / (1 + np.exp(-(logit + kappa * z)))
    ks, ps = np.array(list(answer_probs.keys()), int), np.array(list(answer_probs.values()), float)
    m = rng.choice(ks, size=n, p=ps / ps.sum())
    return rng.binomial(m, q) / m


def fit_persistence(cal: dict, seed: int = SEED) -> tuple[float, float]:
    """Choose (rho, kappa) so the simulated day-level share matches the observed lag-1 autocorrelation and within-person SD."""
    rng = np.random.default_rng(seed)
    best, arg = np.inf, (0.0, 1.0)
    for rho in [0.0, 0.2, 0.4, 0.6, 0.8]:
        for kappa in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
            series = [_simulate_share(80, float(rng.choice(cal["person_share"])), rho, kappa, cal["n_answer_probs"], rng) for _ in range(150)]
            ac = _lag1(series)
            sd = float(np.concatenate([s - s.mean() for s in series]).std())
            loss = (ac - cal["share_lag1"]) ** 2 + (sd - cal["share_within_sd"]) ** 2
            if loss < best:
                best, arg = loss, (rho, kappa)
    return arg


def simulate_panel(cal: dict, beta: float, seed: int, rho: float, kappa: float) -> pd.DataFrame:
    """A panel in the format of ``lifesnaps.build_panel``: participant night counts as observed, consecutive days, one tension share per day and
    SE_t = mu_i + e_t - beta * share_(t-1) (beta = SE gain from share 0 to 1), e_t an AR(1) series."""
    rng = np.random.default_rng(seed)
    phi = float(np.clip(cal["se_lag1"], -0.9, 0.95))
    sd_e = cal["se_within_sd"]
    rows = []
    for i, n in enumerate(cal["night_counts"]):
        n_days = int(n) + 3
        share = _simulate_share(n_days, float(rng.choice(cal["person_share"])), rho, kappa, cal["n_answer_probs"], rng)
        mu = rng.normal(cal["se_mean"], cal["se_between_sd"])
        e = np.zeros(n_days)
        e[0] = rng.normal(0, sd_e)
        for t in range(1, n_days):
            e[t] = phi * e[t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(0, sd_e)
        se = mu + e - beta * np.r_[0.0, share[:-1]]
        se = np.clip(se, 40.0, 100.0)
        se[:3] = np.nan                                      # the first days only provide input history
        rows.append(pd.DataFrame({"id": f"s{i:02d}", "date": pd.date_range("2021-01-01", periods=n_days), "se": se, "fitbit_se": se,
                                  "share": share, "any": (share > 0).astype(float), "n_answers": 2.0, "tib": 450.0}))
    return pd.concat(rows, ignore_index=True)


def power_one(cal: dict, beta: float, sim: int, rho: float, kappa: float, n_perm: int = N_PERM_POWER) -> dict:
    warnings.filterwarnings("ignore")
    panel = simulate_panel(cal, beta, SEED + 1000 + sim, rho, kappa)      # the same data seeds for every beta
    feats = L.features_from_panel(panel)
    fr = L.analysis_frame(feats, 1)
    splits = participant_splits(fr)
    obs = float(np.nanmean(L.fit_predict(fr, "ridge", splits)["effect"]))
    t = L.permutation_test(fr, splits, obs, n_perm=n_perm, seed=sim)
    return {"beta": beta, "sim": sim, "observed_effect": obs, "p_one_sided": t["p_one_sided"], "detected": t["p_one_sided"] <= 0.05,
            "n_nights": int(len(fr))}


def interpolate_bound(power: pd.DataFrame, target: float = POWER_TARGET) -> dict:
    """The beta at which the linearly interpolated power curve first reaches ``target``, rounded UP to the next 0.05."""
    p = power.sort_values("beta").reset_index(drop=True)
    hit = p[p["power"] >= target]
    if hit.empty:
        return {"beta_exact": None, "bound": None}
    i = int(hit.index[0])
    if i == 0:
        exact = float(p.loc[0, "beta"])
    else:
        x0, y0, x1, y1 = p.loc[i - 1, "beta"], p.loc[i - 1, "power"], p.loc[i, "beta"], p.loc[i, "power"]
        exact = float(x0 + (target - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else float(x1)
    return {"beta_exact": exact, "bound": float(np.ceil(exact / 0.05 - 1e-9) * 0.05)}


def summarise(sims: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for beta, g in sims.groupby("beta"):
        k, n = int(g["detected"].sum()), len(g)
        lo, hi = wilson_ci(k, n)
        rows.append({"beta": float(beta), "n_sims": n, "n_detected": k, "power": k / n, "ci_lo": lo, "ci_hi": hi,
                     "mean_observed_effect": float(g["observed_effect"].mean())})
    return pd.DataFrame(rows).sort_values("beta").reset_index(drop=True)


def run_power(cal: dict, n_sims: int = N_SIMS, n_perm: int = N_PERM_POWER, n_jobs: int = 8, betas=None, verbose: bool = True) -> dict:
    from joblib import Parallel, delayed
    rho, kappa = fit_persistence(cal)
    betas = list(betas if betas is not None else BETA_GRID)
    all_sims = []

    def run(bs):
        out = Parallel(n_jobs=n_jobs)(delayed(power_one)(cal, b, j, rho, kappa, n_perm) for b in bs for j in range(n_sims))
        return pd.DataFrame(out)

    sims = run(betas)
    table = summarise(sims)
    while table["power"].max() < POWER_TARGET and betas[-1] < BETA_MAX:       # extend by doubling until 0.80 is reached
        nxt = min(betas[-1] * 2, BETA_MAX)
        if verbose:
            print(f"power still below {POWER_TARGET} at beta={betas[-1]}; adding beta={nxt}", flush=True)
        betas.append(nxt)
        sims = pd.concat([sims, run([nxt])], ignore_index=True)
        table = summarise(sims)
    return {"sims": sims, "power": table, "bound": interpolate_bound(table), "rho": rho, "kappa": kappa, "n_perm": n_perm, "n_sims": n_sims}
