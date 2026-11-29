"""E13: MMASH sanity check (exploratory, between-person; design pre-specified in NEXT_STEPS.md).

One night per participant: actigraphic sleep efficiency vs stress measures taken BEFORE the sleep. Nothing measured after
waking (no "wake up" saliva sample, no morning PANAS) is used. Associations between people, not causal and not a forecast.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from app import comparison

SEED = 20240601
N_BOOT = 2000
NIGHT_START_HOUR, NIGHT_END_HOUR = 18, 6          # same night definition as the PMData correction
IBI_MIN, IBI_MAX, IBI_JUMP = 0.3, 2.0, 0.2        # valid interval 0.3-2.0 s; successive change <= 20%
SEGMENT_SEC, MIN_DIFFS, MIN_SEGMENTS = 300, 100, 3
STAI_RANGE = (20, 80)
MEASURES = {   # key -> (column, label, expected direction vs sleep efficiency)
    "stai_state": ("stai_state", "STAI state anxiety", "negative"),
    "stai_trait": ("stai_trait", "STAI trait anxiety", "negative"),
    "cortisol": ("cortisol_before_sleep", "Before-sleep cortisol", "negative"),
    "hrv": ("hrv_rmssd_median", "Daytime HRV (median 5-min RMSSD, ms)", "positive"),
}
PRIMARY = ("dsi", "Daily Stress Inventory score")


# ------------------------------------------------------------------------------------------------ per-user derivation
def user_dirs(root: Path | str) -> list[Path]:
    root = Path(root)
    dirs = [p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"user_\d+", p.name)]
    return sorted(dirs, key=lambda p: int(p.name.split("_")[1]))


def _clock_seconds(hhmm: str) -> int:
    parts = [int(x) for x in str(hhmm).split(":")]
    return parts[0] * 3600 + parts[1] * 60 + (parts[2] if len(parts) > 2 else 0)


def is_night_clock(hhmm: str) -> bool:
    h = _clock_seconds(hhmm) // 3600
    return h >= NIGHT_START_HOUR or h < NIGHT_END_HOUR


def night_outcome(sleep: pd.DataFrame) -> dict:
    """Sleep efficiency of the night = 100 * sum(TST) / sum(minutes in bed) over the in-bed periods that start 18:00-06:00,
    and the absolute in-bed time (seconds since midnight of recording day 1) of the first of them."""
    if sleep is None or len(sleep) == 0:
        return {"sleep_efficiency": np.nan, "n_sleep_rows": 0, "bed_seconds": np.nan, "minutes_in_bed": np.nan}
    rows = sleep[[is_night_clock(t) for t in sleep["In Bed Time"]]]
    if rows.empty:
        return {"sleep_efficiency": np.nan, "n_sleep_rows": 0, "bed_seconds": np.nan, "minutes_in_bed": np.nan}
    tib = float(rows["Total Minutes in Bed"].sum())
    tst = float(rows["Total Sleep Time (TST)"].sum())
    bed = min((int(d) - 1) * 86400 + _clock_seconds(t) for d, t in zip(rows["In Bed Date"], rows["In Bed Time"]))
    return {"sleep_efficiency": 100.0 * tst / tib if tib > 0 else np.nan, "n_sleep_rows": int(len(rows)),
            "bed_seconds": float(bed), "minutes_in_bed": tib}


def questionnaire_scores(q: pd.DataFrame) -> dict:
    r = q.iloc[0]

    def stai(v):
        v = pd.to_numeric(v, errors="coerce")
        return float(v) if pd.notna(v) and STAI_RANGE[0] <= v <= STAI_RANGE[1] else np.nan
    dsi = pd.to_numeric(r.get("Daily_stress"), errors="coerce")
    return {"dsi": float(dsi) if pd.notna(dsi) else np.nan, "stai_state": stai(r.get("STAI1")),
            "stai_trait": stai(r.get("STAI2"))}


def cortisol_before_sleep(saliva: pd.DataFrame | None) -> float:
    """Cortisol of the sample labelled 'before sleep' only (the 'wake up' sample is never used)."""
    if saliva is None or "SAMPLES" not in saliva:
        return np.nan
    s = saliva[saliva["SAMPLES"].astype(str).str.strip().str.lower() == "before sleep"]
    return float(s["Cortisol NORM"].iloc[0]) if len(s) else np.nan


def segment_rmssd(rr: pd.DataFrame, bed_seconds: float) -> pd.DataFrame:
    """RMSSD (ms) of every complete 5-minute segment that ends before ``bed_seconds``. A successive difference counts if both
    intervals are valid (0.3-2.0 s) and the change is at most 20% of the earlier interval; a segment needs >= MIN_DIFFS of them."""
    if rr is None or len(rr) == 0 or not np.isfinite(bed_seconds):
        return pd.DataFrame(columns=["segment", "rmssd_ms", "n_diffs"])
    secs = rr["time"].map(_clock_seconds).to_numpy(float)
    t = (rr["day"].to_numpy(float) - 1) * 86400 + secs
    ibi = rr["ibi_s"].to_numpy(float)
    valid = (ibi >= IBI_MIN) & (ibi <= IBI_MAX)
    prev = np.r_[np.nan, ibi[:-1]]
    ok = valid & np.r_[False, valid[:-1]] & (np.abs(ibi - prev) <= IBI_JUMP * prev)
    d = np.where(ok, ibi - prev, np.nan)
    seg = np.floor(t / SEGMENT_SEC).astype(int)
    df = pd.DataFrame({"segment": seg, "d": d})
    df = df[(df["segment"] + 1) * SEGMENT_SEC <= bed_seconds]
    out = []
    for s, g in df.groupby("segment"):
        dd = g["d"].dropna().to_numpy()
        if len(dd) >= MIN_DIFFS:
            out.append({"segment": int(s), "rmssd_ms": float(np.sqrt(np.mean(dd ** 2)) * 1000.0), "n_diffs": int(len(dd))})
    return pd.DataFrame(out, columns=["segment", "rmssd_ms", "n_diffs"])


def daytime_hrv(rr: pd.DataFrame | None, bed_seconds: float) -> dict:
    seg = segment_rmssd(rr, bed_seconds)
    if len(seg) < MIN_SEGMENTS:
        return {"hrv_rmssd_median": np.nan, "n_hrv_segments": int(len(seg))}
    return {"hrv_rmssd_median": float(seg["rmssd_ms"].median()), "n_hrv_segments": int(len(seg))}


def _read(path: Path):
    return pd.read_csv(path, index_col=0) if path.exists() else None


def build_table(root: Path | str) -> pd.DataFrame:
    """One row per user with the outcome and the pre-sleep measures (NaN where a file or value is missing)."""
    rows = []
    for d in user_dirs(root):
        sleep, q = _read(d / "sleep.csv"), _read(d / "questionnaire.csv")
        out = night_outcome(sleep)
        rr = _read(d / "RR.csv")
        row = {"user": d.name, **out}
        row.update(questionnaire_scores(q) if q is not None and len(q) else {"dsi": np.nan, "stai_state": np.nan,
                                                                              "stai_trait": np.nan})
        row["cortisol_before_sleep"] = cortisol_before_sleep(_read(d / "saliva.csv"))
        row.update(daytime_hrv(rr, out["bed_seconds"]))
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ statistics
def min_detectable_rho(n: int, alpha: float = 0.05, power: float = 0.8, two_sided: bool = False, spearman: bool = True) -> float:
    """Smallest |rho| detectable with the given power: atanh(r) = (z_alpha + z_power) * SE(r), SE = sqrt(c / (n - 3)), c = 1 + r^2/2
    for Spearman (Fieller) and 1 for Pearson."""
    if n <= 4:
        return float("nan")
    z = stats.norm.ppf(1 - (alpha / 2 if two_sided else alpha)) + stats.norm.ppf(power)
    f = lambda r: np.arctanh(r) - z * np.sqrt((1 + (r * r / 2 if spearman else 0.0)) / (n - 3))  # noqa: E731
    return float(brentq(f, 1e-6, 0.99999))


def spearman_summary(x, y, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Spearman rho on complete pairs, one-sided (rho < 0) and two-sided p, 95% percentile participant bootstrap CI."""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    n = len(d)
    out = {"n": n, "rho": np.nan, "p_one_sided_less": np.nan, "p_two_sided": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
           "n_boot_used": 0}
    if n < 4 or d["x"].nunique() < 2 or d["y"].nunique() < 2:
        return out
    r = stats.spearmanr(d["x"], d["y"])
    out["rho"] = float(r.statistic)
    out["p_two_sided"] = float(r.pvalue)
    out["p_one_sided_less"] = float(stats.spearmanr(d["x"], d["y"], alternative="less").pvalue)
    rng = np.random.default_rng(seed)
    xs, ys = d["x"].to_numpy(), d["y"].to_numpy()
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bx, by = xs[idx], ys[idx]
        if np.ptp(bx) == 0 or np.ptp(by) == 0:
            continue                                   # constant variable in this resample: correlation undefined
        boots.append(stats.spearmanr(bx, by).statistic)
    boots = np.asarray(boots)
    out["n_boot_used"] = int(len(boots))
    if len(boots):
        out["ci_lo"], out["ci_hi"] = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return out


def run_e13(table: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    t = table.dropna(subset=["sleep_efficiency"]).reset_index(drop=True)      # participants without a night are excluded
    rows = []
    prim = spearman_summary(t[PRIMARY[0]], t["sleep_efficiency"], n_boot)
    rows.append({"role": "primary", "measure": PRIMARY[1], "key": PRIMARY[0], "expected": "negative", **prim,
                 "mdr_80pct_one_sided": min_detectable_rho(prim["n"], 0.05, 0.8, False),
                 "mdr_80pct_two_sided": min_detectable_rho(prim["n"], 0.05, 0.8, True)})
    sec = []
    for key, (col, label, expected) in MEASURES.items():
        s = spearman_summary(t[col], t["sleep_efficiency"], n_boot)
        sec.append({"role": "secondary", "measure": label, "key": key, "expected": expected, **s,
                    "mdr_80pct_one_sided": min_detectable_rho(s["n"], 0.05, 0.8, False),
                    "mdr_80pct_two_sided": min_detectable_rho(s["n"], 0.05, 0.8, True)})
    p = np.array([r["p_two_sided"] if np.isfinite(r["p_two_sided"]) else 1.0 for r in sec])
    for r, adj in zip(sec, comparison.holm_adjust(p)):
        r["p_holm"] = float(adj)
    res = pd.DataFrame(rows + sec)
    verdict = e13_verdict(prim)
    n_all = int(len(table))
    return {"table": t, "all_users": table, "correlations": res, "verdict": verdict, "n_users": n_all,
            "n_with_night": int(len(t)), "mdr_n22_one_sided": min_detectable_rho(22, 0.05, 0.8, False),
            "mdr_n22_two_sided": min_detectable_rho(22, 0.05, 0.8, True)}


def e13_verdict(prim: dict, alpha: float = 0.05) -> dict:
    """H1 (negative correlation) is supported only if the one-sided p < alpha and rho < 0."""
    ok = bool(np.isfinite(prim["p_one_sided_less"]) and prim["rho"] < 0 and prim["p_one_sided_less"] < alpha)
    return {"supported": ok, "sentence": ("H1 supported: a negative correlation between the Daily Stress Inventory score and sleep "
                                          "efficiency (one-sided p < 0.05)." if ok else
                                          "H1 not supported: the Daily Stress Inventory score and sleep efficiency do not show a "
                                          "significant negative correlation (one-sided p >= 0.05 or rho >= 0).")}
