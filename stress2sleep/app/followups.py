"""Exploratory follow-up analyses (E9 both directions, E10 calibrated power).

These were NOT part of the pre-specified analysis plan; every output built from this module is labelled
"Exploratory follow-up". Same rules as the rest of the project: leave-one-participant-out folds, everything
data-dependent fitted on training folds only, paired tests over participants.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import comparison, config
from app.data.pmdata_loader import is_night_start
from app.data.synthetic import SCMConfig, calibrate_from_real, generate
from app.evaluation import participant_splits, stress_permutation_test
from app.features import build_features, labelled

EXPLORATORY_LABEL = "Exploratory follow-up (not part of the pre-specified analysis plan)"
BOOTSTRAP_SEED = 20240601


# ============================================================================================= E9: timing check
def _read_sleep_ends(path: Path) -> pd.DataFrame:
    """One row per night: dateOfSleep (the morning the night ended) and the local wake-up time."""
    with open(path, "r", encoding="utf-8") as fh:
        logs = json.load(fh)
    if isinstance(logs, dict):
        logs = logs.get("sleep", [])
    rows = []
    for item in logs:
        if item.get("mainSleep", item.get("isMainSleep", True)) is False:
            continue
        if item.get("dateOfSleep") is None or item.get("endTime") is None:
            continue
        if config.PMDATA_NIGHT_FILTER and not is_night_start(item.get("startTime")):
            continue  # same data definition as the loader: only logs starting 18:00-06:00 are nights
        rows.append({"night_end_date": pd.to_datetime(item["dateOfSleep"]).normalize(),
                     "wake_time": pd.to_datetime(item["endTime"], errors="coerce"),
                     "bed_time": pd.to_datetime(item.get("startTime"), errors="coerce")})
    sl = pd.DataFrame(rows).dropna(subset=["night_end_date", "wake_time"])
    if sl.empty:
        return pd.DataFrame(columns=["night_end_date", "wake_time", "bed_time"])
    return sl.sort_values("wake_time").groupby("night_end_date", as_index=False).last()


def report_time_check(root: Path | str | None = None, tz: str | None = None) -> dict:
    """When is stress reported (local clock hour of ``effective_time_frame``) and is the report made after the
    night it is paired with has ended?

    Returns the hour histogram of all reports, a per-participant summary, and ``after_wake_share``: among days
    that have both a report and a night ending that morning, the share where the EARLIEST report of the day is
    later than the wake-up time (fitbit ``endTime``, local clock). That is the condition under which "tonight's
    SE -> tomorrow's stress" does not use information that arrives after the stress report."""
    root = Path(root or config.RAW_PMDATA_DIR)
    tz = tz or config.PMDATA_TIMEZONE
    hours, per_p, matched = [], [], []
    for pdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("p")):
        wpath, spath = pdir / "pmsys" / "wellness.csv", pdir / "fitbit" / "sleep.json"
        if not (wpath.exists() and spath.exists()):
            continue
        w = pd.read_csv(wpath)
        w.columns = [c.strip().lower() for c in w.columns]
        if "effective_time_frame" not in w.columns or "stress" not in w.columns:
            continue
        ts = pd.to_datetime(w["effective_time_frame"], errors="coerce", utc=True).dt.tz_convert(tz)
        ts = ts.dt.tz_localize(None)
        ok = ts.notna() & pd.to_numeric(w["stress"], errors="coerce").notna()
        ts = ts[ok]
        h = ts.dt.hour + ts.dt.minute / 60.0
        hours.append(pd.DataFrame({"participant_id": pdir.name, "hour": ts.dt.hour, "clock": h}))
        per_p.append({"participant_id": pdir.name, "n_reports": int(len(ts)),
                      "median_hour": float(h.median()), "p10_hour": float(h.quantile(0.1)),
                      "p90_hour": float(h.quantile(0.9)),
                      "share_05_to_12": float(((h >= 5) & (h < 12)).mean())})
        sl = _read_sleep_ends(spath)
        day = (pd.DataFrame({"date": ts.dt.normalize(), "t": ts}).sort_values("t")
               .groupby("date").agg(first_report=("t", "first"), last_report=("t", "last")).reset_index())
        # night that ENDED on the morning of this date (for "report after waking up")
        m = day.merge(sl[["night_end_date", "wake_time"]], left_on="date", right_on="night_end_date", how="left")
        # night that STARTS on the evening of this date = the one ending the next morning (for "report before bed")
        nxt = sl.assign(date=sl["night_end_date"] - pd.Timedelta(days=1))[["date", "bed_time"]]
        m = m.merge(nxt, on="date", how="left")
        m["participant_id"] = pdir.name
        m["after_wake"] = np.where(m["wake_time"].notna(), m["first_report"] >= m["wake_time"], np.nan)
        m["before_bed"] = np.where(m["bed_time"].notna(), m["last_report"] <= m["bed_time"], np.nan)
        m["gap_h"] = (m["first_report"] - m["wake_time"]).dt.total_seconds() / 3600
        matched.append(m[["participant_id", "date", "after_wake", "before_bed", "gap_h"]])
    allh = pd.concat(hours, ignore_index=True)
    hist = allh["hour"].value_counts().reindex(range(24), fill_value=0).sort_index()
    hist = pd.DataFrame({"hour": hist.index, "n_reports": hist.values,
                         "share": hist.values / max(int(hist.sum()), 1)})
    days = pd.concat(matched, ignore_index=True)
    mt = days.dropna(subset=["after_wake"])
    mb = days.dropna(subset=["before_bed"])
    clock = allh["clock"]
    return {
        "timezone": tz,
        "n_reports": int(len(allh)),
        "n_participants": int(allh["participant_id"].nunique()),
        "hist": hist,
        "by_participant": pd.DataFrame(per_p),
        "share_05_to_12": float(((clock >= 5) & (clock < 12)).mean()),
        "share_12_to_18": float(((clock >= 12) & (clock < 18)).mean()),
        "share_18_to_05": float(((clock >= 18) | (clock < 5)).mean()),
        "median_hour": float(clock.median()),
        "days": days,
        "n_matched_days": int(len(mt)),
        "after_wake_share": float(mt["after_wake"].mean()) if len(mt) else float("nan"),
        "n_bed_days": int(len(mb)),
        "before_bed_share": float(mb["before_bed"].mean()) if len(mb) else float("nan"),
        "gap_h_median": float(mt["gap_h"].median()) if len(mt) else float("nan"),
        "gap_h_p05": float(mt["gap_h"].quantile(0.05)) if len(mt) else float("nan"),
    }


# ============================================================================================= E9: both directions
CONTROLS_A = ["se_baseline", "se_prev"]            # SE history known by the morning of day d
CONTROLS_B = ["stress_pastmean", "stress"]         # stress history known by the evening of day d
PREDICTOR_A = "stress"                             # today's stress -> tonight's SE
PREDICTOR_B = "se_next"                            # tonight's SE (night d -> d+1, ends the morning of d+1) -> tomorrow's stress


def build_direction_frame(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per participant-day d on a calendar-correct grid with
    ``stress`` (day d), ``se_prev`` (night ending the morning of d), ``se_next`` (night d -> d+1),
    ``stress_next`` (stress reported on day d+1) and past-only baselines.

    * ``se_baseline``: mean of the nights that ended on or before the morning of day d (as in the main model).
    * ``stress_pastmean``: mean of stress on days < d (day d itself is a separate control)."""
    parts = []
    for pid, g in daily.groupby("participant_id", sort=True):
        g = g.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.normalize()
        g = g.sort_values("date").set_index("date")
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
        out = pd.DataFrame(index=g.index)
        out["participant_id"] = pid
        out["stress"] = g["stress"]
        out["se_prev"] = g["se_prev"] if "se_prev" in g else np.nan
        out["se_next"] = g["se_next"]
        out["stress_next"] = g["stress"].shift(-1)
        out["se_baseline"] = out["se_prev"].expanding(min_periods=1).mean()
        out["stress_pastmean"] = g["stress"].shift(1).expanding(min_periods=1).mean()
        parts.append(out.rename_axis("date").reset_index())
    return pd.concat(parts, ignore_index=True)


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))


def _loso_ridge(data: pd.DataFrame, target: str, cols: list[str], splits) -> np.ndarray:
    pred = np.full(len(data), np.nan)
    y = data[target].to_numpy(dtype=float)
    X = data[cols]
    for tr, te in splits:
        m = _ridge().fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
    return pred


def _loso_mean(data: pd.DataFrame, target: str, splits) -> np.ndarray:
    pred = np.full(len(data), np.nan)
    y = data[target].to_numpy(dtype=float)
    for tr, te in splits:
        pred[te] = np.mean(y[tr])
    return pred


def within_person_slope(data: pd.DataFrame, target: str, predictor: str, controls: list[str],
                        n_boot: int = 2000, seed: int = BOOTSTRAP_SEED) -> dict:
    """Descriptive (in-sample) within-person association: every variable is centred on the participant's own
    mean, then ``target ~ predictor + controls`` by OLS. The CI is a participant bootstrap (whole participants
    resampled). It describes association in these data, not a causal effect, and uses complete cases only."""
    cols = [target, predictor] + controls
    d = data.dropna(subset=cols)[["participant_id"] + cols].copy()
    pids = d["participant_id"].unique()
    d[cols] = d[cols] - d.groupby("participant_id")[cols].transform("mean")
    X = d[[predictor] + controls].to_numpy(float)
    y = d[target].to_numpy(float)
    stats = {}
    for pid in pids:
        idx = (d["participant_id"] == pid).to_numpy()
        Xi, yi = X[idx], y[idx]
        stats[pid] = (Xi.T @ Xi, Xi.T @ yi)

    def solve(ids) -> float:
        xtx = sum(stats[i][0] for i in ids)
        xty = sum(stats[i][1] for i in ids)
        return float(np.linalg.lstsq(xtx, xty, rcond=None)[0][0])

    beta = solve(pids)
    rng = np.random.default_rng(seed)
    boot = np.array([solve(rng.choice(pids, size=len(pids), replace=True)) for _ in range(n_boot)])
    sd_x, sd_y = float(np.std(X[:, 0])), float(np.std(y))
    return {"beta": beta, "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
            "beta_std": beta * sd_x / sd_y if sd_y > 0 else float("nan"),
            "n_rows": int(len(d)), "n_participants": int(len(pids)),
            "boot_share_negative": float(np.mean(boot < 0)), "boot_share_positive": float(np.mean(boot > 0))}


def run_direction(frame: pd.DataFrame, name: str, target: str, predictor: str, controls: list[str],
                  personal_col: str) -> dict:
    """Leave-one-participant-out comparison of four predictors of ``target`` on identical rows and folds:
    population mean, personal baseline (``personal_col``, past-only), ridge on the controls alone, and ridge on
    controls + ``predictor``. The question is whether ``predictor`` adds anything beyond the person's own history."""
    data = frame.dropna(subset=[target, predictor]).reset_index(drop=True)
    splits = participant_splits(data)
    mean_pred = _loso_mean(data, target, splits)
    pers = data[personal_col].to_numpy(float)
    pers = np.where(np.isnan(pers), mean_pred, pers)
    preds = {
        "population_mean": mean_pred,
        "personal_baseline": pers,
        "ridge_controls_only": _loso_ridge(data, target, controls, splits),
        "ridge_controls_plus_predictor": _loso_ridge(data, target, controls + [predictor], splits),
    }
    yframe = pd.DataFrame({"participant_id": data["participant_id"], "se_next": data[target]})  # helper wants this name
    mae = pd.DataFrame({k: comparison.per_participant_mae(yframe, v) for k, v in preds.items()})
    y = data[target].to_numpy(float)
    rows = [{"direction": name, "model": k, "mae_pooled": float(np.mean(np.abs(y - v))),
             "mae_participant_mean": float(mae[k].mean())} for k, v in preds.items()]
    tests = []
    for ref in ["ridge_controls_only", "personal_baseline"]:
        sub = mae[["ridge_controls_plus_predictor", ref]]
        ci = comparison.bootstrap_diff_ci(sub, ref)
        tests.append({"direction": name, "comparison": f"ridge_controls_plus_predictor vs {ref}",
                      "mae_diff": float((sub["ridge_controls_plus_predictor"] - sub[ref]).mean()),
                      "ci_lo": float(ci["ci_lo"].iloc[0]), "ci_hi": float(ci["ci_hi"].iloc[0]),
                      "wilcoxon_p": comparison.wilcoxon_p(sub["ridge_controls_plus_predictor"], sub[ref])})
    slope = within_person_slope(data, target, predictor, controls)
    return {"name": name, "n_rows": int(len(data)), "n_participants": int(data["participant_id"].nunique()),
            "models": pd.DataFrame(rows), "tests": pd.DataFrame(tests), "per_participant": mae,
            "slope": {"direction": name, **slope}}


def add_timing_flags(frame: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """``stress_report_before_bed`` (the day-d report was made before that evening's bedtime) and
    ``next_report_after_wake`` (the day d+1 report was made after the night d -> d+1 had ended). NaN = unknown."""
    d = days[["participant_id", "date", "after_wake", "before_bed"]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    out = frame.merge(d[["participant_id", "date", "before_bed"]].rename(columns={"before_bed": "stress_report_before_bed"}),
                      on=["participant_id", "date"], how="left")
    nxt = d[["participant_id", "date", "after_wake"]].copy()
    nxt["date"] = nxt["date"] - pd.Timedelta(days=1)
    return out.merge(nxt.rename(columns={"after_wake": "next_report_after_wake"}), on=["participant_id", "date"], how="left")


def run_both_directions(daily: pd.DataFrame, timing_days: pd.DataFrame | None = None) -> dict:
    """Both directions with the same machinery. With ``timing_days`` (from :func:`report_time_check`) also a
    sensitivity run per direction that keeps only days where the timing assumption demonstrably holds."""
    fr = build_direction_frame(daily)
    if timing_days is not None:
        fr = add_timing_flags(fr, timing_days)
    runs = [run_direction(fr, "A: today's stress -> tonight's SE", "se_next", PREDICTOR_A, CONTROLS_A, "se_baseline"),
            run_direction(fr, "B: tonight's SE -> tomorrow's stress", "stress_next", PREDICTOR_B, CONTROLS_B,
                          "stress_pastmean")]
    sens = []
    if timing_days is not None:
        sa = fr[fr["stress_report_before_bed"] == True]  # noqa: E712
        sb = fr[fr["next_report_after_wake"] == True]  # noqa: E712
        sens = [run_direction(sa, "A (sensitivity: stress reported before bedtime)", "se_next", PREDICTOR_A,
                              CONTROLS_A, "se_baseline"),
                run_direction(sb, "B (sensitivity: next-day report after waking)", "stress_next", PREDICTOR_B,
                              CONTROLS_B, "stress_pastmean")]
    allruns = runs + sens
    tests = pd.concat([r["tests"] for r in allruns], ignore_index=True)
    prim = tests["comparison"].str.endswith("ridge_controls_only") & tests["direction"].isin(
        [r["name"] for r in runs])
    # Primary comparison per direction (does the predictor add beyond the person's own history?): Holm over 2.
    tests["p_holm_primary"] = np.nan
    tests.loc[prim, "p_holm_primary"] = comparison.holm_adjust(tests.loc[prim, "wilcoxon_p"])
    return {"runs": allruns, "A": runs[0], "B": runs[1], "tests": tests,
            "models": pd.concat([r["models"] for r in allruns], ignore_index=True),
            "slopes": pd.DataFrame([r["slope"] for r in allruns]),
            "n": pd.DataFrame([{"direction": r["name"], "n_rows": r["n_rows"], "n_participants": r["n_participants"]}
                               for r in allruns]),
            "per_participant": pd.concat([r["per_participant"].assign(direction=r["name"]) for r in allruns]
                                         ).reset_index(names="participant_id")}


# ============================================================================================= E10: power
def mean_true_gain(cfg: SCMConfig) -> float:
    d = generate(cfg)
    return float(d["true_gain_minus1"].mean())


def config_for_gain(base: SCMConfig, target_gain: float, n_probe: int = 300, probe_seed: int = 777) -> SCMConfig:
    """``base`` with ``effect_scale`` set so the SCM's mean true gain from one level less stress equals
    ``target_gain`` SE points (found on a large probe dataset, so it does not depend on the 16-person sample).
    ``target_gain = 0`` gives the exact null (effect_scale = 0)."""
    from scipy.optimize import brentq
    if target_gain <= 0:
        return replace(base, effect_scale=0.0)
    probe = replace(base, n_participants=n_probe, seed=probe_seed, beta_within=0.15, beta_between=0.0, beta_carry=0.0)
    f = lambda s: mean_true_gain(replace(probe, effect_scale=s)) - target_gain  # noqa: E731
    hi = 1.0
    while f(hi) < 0 and hi < 64:
        hi *= 2
    scale = brentq(f, 0.0, hi, xtol=1e-3)
    return replace(base, beta_within=0.15, beta_between=0.0, beta_carry=0.0, effect_scale=float(scale))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def smallest_effect_at_power(power: pd.DataFrame, level: float = 0.8) -> dict:
    """First effect size on the grid whose power >= ``level`` and a linear interpolation between grid points."""
    p = power.sort_values("target_gain").reset_index(drop=True)
    hit = p[p["power"] >= level]
    grid = float(hit["target_gain"].iloc[0]) if len(hit) else None
    interp = None
    if grid is not None:
        i = int(hit.index[0])
        if i == 0:
            interp = grid
        else:
            x0, y0 = float(p.loc[i - 1, "target_gain"]), float(p.loc[i - 1, "power"])
            x1, y1 = float(p.loc[i, "target_gain"]), float(p.loc[i, "power"])
            interp = x0 + (level - y0) * (x1 - x0) / (y1 - y0) if y1 > y0 else x1
    return {"grid": grid, "interpolated": interp}


def power_one_simulation(cfg_dict: dict, effect_scale: float, sim: int, n_perm: int, sim_seed_base: int = 1000) -> dict:
    """One simulated study at one effect size: data -> ridge, leave-one-participant-out -> within-person
    stress permutation test (``n_perm`` permutations). Datasets use the same seeds across effect sizes
    (common random numbers), so power differences between effect sizes are not simulation noise."""
    import warnings
    warnings.filterwarnings("ignore")
    cfg = replace(SCMConfig(**cfg_dict), effect_scale=effect_scale, seed=sim_seed_base + sim)
    f = labelled(build_features(generate(cfg)))
    t = stress_permutation_test(f, {"kind": "ridge"}, n_perm=n_perm, seed=sim)
    return {"sim": sim, "effect_scale": effect_scale,
            "realised_true_gain": float(f["true_gain_minus1"].mean()), **t}


def run_power_analysis(real_daily: pd.DataFrame, gains=(0.0, 0.25, 0.5, 1.0, 1.5), n_sims: int = 20,
                       n_perm: int = 19, n_jobs: int = 6, alpha: float = 0.05, verbose: bool = True,
                       n_probe: int = 300) -> dict:
    from joblib import Parallel, delayed
    base = calibrate_from_real(real_daily)
    cfgs = {g: config_for_gain(base, g, n_probe=n_probe) for g in gains}
    if verbose:
        print("calibrated effect_scale per target gain:", {g: round(c.effect_scale, 3) for g, c in cfgs.items()},
              flush=True)
    tasks = [(g, j) for g in gains for j in range(n_sims)]
    out = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(power_one_simulation)(cfgs[g].to_dict(), cfgs[g].effect_scale, j, n_perm) for g, j in tasks)
    sims = pd.DataFrame(out)
    sims.insert(0, "target_gain", [g for g, _ in tasks])
    sims["detected"] = sims["p_value"] <= alpha
    rows = []
    for g in gains:
        s = sims[sims["target_gain"] == g]
        k, n = int(s["detected"].sum()), len(s)
        lo, hi = wilson_ci(k, n)
        rows.append({"target_gain": g, "effect_scale": cfgs[g].effect_scale, "n_sims": n, "n_detected": k,
                     "power": k / n, "ci_lo": lo, "ci_hi": hi,
                     "realised_true_gain_mean": float(s["realised_true_gain"].mean()),
                     "est_gain_mean": float(s["observed_gain"].mean()),
                     "null_gain_mean": float(s["null_mean_gain"].mean()),
                     "excess_gain_mean": float(s["excess_gain"].mean())})
    return {"base_cfg": base, "power": pd.DataFrame(rows), "sims": sims, "n_perm": n_perm, "alpha": alpha}
