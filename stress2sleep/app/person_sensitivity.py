"""E8: person-specific stress sensitivity (exploratory follow-up).

For every participant: the within-person slope of next-night SE on today's stress, a within-person permutation test,
Benjamini-Hochberg across participants, and how much that person's stress actually varies (a person whose stress
barely moves cannot show an effect, however large it is). The slopes are compared with the mixed model's random
slopes. Everything here is descriptive and in-sample: there is no train/test split because nothing is predicted.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from app.followups import EXPLORATORY_LABEL, build_direction_frame

SEED = 20240601
LOW_VARIATION_SD = 0.5          # stress levels; descriptive flag, chosen before looking at the slopes
ALPHA = 0.05
Z_POWER80 = 2.8                  # (1.96 + 0.84): minimum detectable effect = 2.8 standard errors


# ------------------------------------------------------------------------------------------------- statistics
def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), returned in the input order."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def ols_slope(x, y) -> dict:
    """Simple OLS slope of y on x with its (naive, independent-errors) standard error."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    if n < 5 or sxx <= 1e-12:
        return {"slope": np.nan, "se": np.nan, "n": n}
    b = float(xc @ yc) / sxx
    rss = float(((yc - b * xc) ** 2).sum())
    return {"slope": b, "se": float(np.sqrt(rss / (n - 2) / sxx)), "n": n}


def shuffle_p(x, y, n_perm: int = 10000, seed: int = SEED) -> float:
    """Two-sided within-person permutation p: stress values shuffled among this person's own days."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    if len(x) < 5 or sxx <= 1e-12:
        return 1.0
    obs = abs(float(xc @ yc) / sxx)
    rng = np.random.default_rng(seed)
    perm = rng.permuted(np.tile(xc, (n_perm, 1)), axis=1)
    null = np.abs(perm @ yc / sxx)
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


def circular_shift_p(s_grid, y_grid) -> float:
    """Two-sided p from circular shifts of the stress series on the calendar grid (NaN = unlogged day). Keeps the
    day-to-day autocorrelation of both series, so slow trends cannot manufacture a 'significant' slope. Uses every
    non-zero shift (exact, no randomness)."""
    s, y = np.asarray(s_grid, float), np.asarray(y_grid, float)
    ok = ~np.isnan(s) & ~np.isnan(y)
    if ok.sum() < 5 or np.nanstd(s[ok]) < 1e-9:
        return 1.0
    obs = abs(ols_slope(s[ok], y[ok])["slope"])
    null = []
    for k in range(1, len(s)):
        sk = np.roll(s, k)
        m = ~np.isnan(sk) & ~np.isnan(y)
        if m.sum() >= 5 and np.std(sk[m]) > 1e-9:
            null.append(abs(ols_slope(sk[m], y[m])["slope"]))
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs - 1e-12)) / (len(null) + 1)) if len(null) else 1.0


def stress_variation(s) -> dict:
    s = np.asarray(s, float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return {"stress_mean": np.nan, "stress_sd": np.nan, "stress_n_levels": 0, "stress_modal_share": np.nan,
                "stress_min": np.nan, "stress_max": np.nan}
    vals, counts = np.unique(s, return_counts=True)
    return {"stress_mean": float(s.mean()), "stress_sd": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "stress_n_levels": int(len(vals)), "stress_modal_share": float(counts.max() / len(s)),
            "stress_min": float(s.min()), "stress_max": float(s.max())}


# ------------------------------------------------------------------------------------------------- mixed model
def mixed_model_slopes(data: pd.DataFrame) -> dict:
    """Descriptive random-intercept + random-slope model on all participants (same rows as the OLS slopes):
    ``se_next ~ x`` with x = today's stress centred on the person's own mean. Returns the fixed slope, the
    random-slope SD, the intercept-slope correlation and each person's BLUP slope (fixed + random)."""
    import statsmodels.formula.api as smf
    d = data.copy()
    d["x"] = d["stress"] - d.groupby("participant_id")["stress"].transform("mean")
    out = {"structure": None, "fixed_slope": np.nan, "slope_sd": np.nan, "corr": np.nan, "blup": {}, "optimiser": None}
    for struct, kw in [("slope", {"re_formula": "~x"}), ("intercept", {})]:
        best = None
        # Variance-component fits are prone to stopping at poor local optima (here: L-BFGS alone ended 15 REML
        # log-likelihood units below Powell). Try several optimisers and keep the highest likelihood.
        for method in (["lbfgs", "powell"], "powell", "bfgs", "lbfgs"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = smf.mixedlm("se_next ~ x", d, groups=d["participant_id"], **kw).fit(reml=True, method=method)
            except Exception:
                continue
            if not np.all(np.isfinite(fit.params)) or not np.isfinite(fit.llf):
                continue
            if best is None or fit.llf > best[0].llf:
                best = (fit, method)
        if best is None:
            continue
        fit, method = best
        fixed = float(fit.fe_params["x"])
        out.update(structure=struct, fixed_slope=fixed, optimiser=str(method), llf=float(fit.llf))
        if struct == "slope":
            cov = np.asarray(fit.cov_re)
            sd_int, sd_slope = float(np.sqrt(max(cov[0, 0], 0))), float(np.sqrt(max(cov[1, 1], 0)))
            out["slope_sd"] = sd_slope
            out["corr"] = float(cov[0, 1] / (sd_int * sd_slope)) if sd_int > 0 and sd_slope > 1e-6 else np.nan
            out["blup"] = {g: fixed + float(re.iloc[-1]) for g, re in fit.random_effects.items()}
        else:
            out["slope_sd"] = 0.0
            out["blup"] = {g: fixed for g in fit.random_effects}
        return out
    return out


# ------------------------------------------------------------------------------------------------- the analysis
def run_person_sensitivity(daily: pd.DataFrame, n_perm: int = 10000, seed: int = SEED) -> dict:
    fr = build_direction_frame(daily)
    rows = []
    for pid, g in fr.groupby("participant_id", sort=True):
        g = g.sort_values("date")
        s_grid, y_grid = g["stress"].to_numpy(float), g["se_next"].to_numpy(float)
        ok = ~np.isnan(s_grid) & ~np.isnan(y_grid)
        x, y = s_grid[ok], y_grid[ok]
        fit = ols_slope(x, y)
        var = stress_variation(x)
        mde = Z_POWER80 * fit["se"] if np.isfinite(fit["se"]) else np.nan
        rows.append({"participant_id": pid, "n_days": int(ok.sum()), **var, "slope": fit["slope"], "se_slope": fit["se"],
                     "min_detectable_slope_80pct": mde,
                     "p_shuffle": shuffle_p(x, y, n_perm, seed + len(rows)),
                     "p_circular": circular_shift_p(s_grid, y_grid)})
    t = pd.DataFrame(rows)
    t["low_variation"] = (t["stress_sd"] < LOW_VARIATION_SD) | t["stress_sd"].isna()
    t["q_bh"] = bh_adjust(t["p_shuffle"])
    t["q_bh_circular"] = bh_adjust(t["p_circular"])
    adequate = ~t["low_variation"]
    t["q_bh_adequate_only"] = np.nan
    if adequate.sum() > 0:
        t.loc[adequate, "q_bh_adequate_only"] = bh_adjust(t.loc[adequate, "p_shuffle"])
    t["significant"] = t["q_bh"] < ALPHA
    t["significant_circular"] = t["q_bh_circular"] < ALPHA
    t["direction"] = np.where(t["slope"].isna(), "n/a", np.where(t["slope"] < 0, "negative (more stress, lower SE)",
                                                                  "positive (more stress, higher SE)"))
    data = fr.dropna(subset=["stress", "se_next"])
    mm = mixed_model_slopes(data)
    t["lmm_blup_slope"] = t["participant_id"].map(mm["blup"])
    return {"table": t, "mixed": mm, "n_perm": n_perm}


def heterogeneity(t: pd.DataFrame) -> dict:
    """Is there real between-person spread in the slopes beyond sampling noise? DerSimonian-Laird random-effects
    estimate: Cochran's Q over participants, tau^2 = max(0, (Q - (k-1)) / (sum w - sum w^2 / sum w)), w = 1/SE^2.
    The standard errors are naive (independent errors), so Q is optimistic when nights are autocorrelated."""
    from scipy.stats import chi2
    ok = t.dropna(subset=["slope", "se_slope"])
    ok = ok[ok["se_slope"] > 0]
    k = len(ok)
    if k < 3:
        return {"obs_sd": np.nan, "mean_se": np.nan, "tau": np.nan, "q": np.nan, "q_p": np.nan, "k": k}
    w = 1.0 / ok["se_slope"].to_numpy() ** 2
    b = ok["slope"].to_numpy()
    bw = float((w * b).sum() / w.sum())
    q = float((w * (b - bw) ** 2).sum())
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    return {"obs_sd": float(np.std(b, ddof=1)), "mean_se": float(np.sqrt((ok["se_slope"] ** 2).mean())),
            "tau": float(np.sqrt(tau2)), "q": q, "q_p": float(chi2.sf(q, k - 1)), "k": k}


# ------------------------------------------------------------------------------------------------- report
def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _binom_two_sided(k: int, n: int) -> float:
    from scipy.stats import binomtest
    return float(binomtest(k, n, 0.5).pvalue)


def e8_summary(res: dict, e6_slopes: pd.DataFrame | None = None, source: str = "pmdata") -> str:
    t, mm, n_perm = res["table"], res["mixed"], res["n_perm"]
    n = len(t)
    low = t[t["low_variation"]]
    sig, sigc = t[t["significant"]], t[t["significant_circular"]]
    neg, pos = int((t["slope"] < 0).sum()), int((t["slope"] > 0).sum())
    nominal = int((t["p_shuffle"] < ALPHA).sum())
    het = heterogeneity(t)
    top = t.sort_values("stress_sd")
    var_tbl = top[["participant_id", "n_days", "stress_mean", "stress_sd", "stress_n_levels", "stress_modal_share",
                   "stress_min", "stress_max"]].copy()
    var_tbl["n_days"] = var_tbl["n_days"].astype(int).astype(str)
    var_tbl["stress_n_levels"] = var_tbl["stress_n_levels"].astype(int).astype(str)
    var_tbl.columns = ["participant", "days", "mean stress", "SD", "levels used", "share on most common level",
                       "min", "max"]
    res_tbl = t[["participant_id", "stress_sd", "slope", "se_slope", "min_detectable_slope_80pct", "p_shuffle",
                 "q_bh", "p_circular", "q_bh_circular", "lmm_blup_slope", "low_variation"]].copy()
    res_tbl["low_variation"] = np.where(res_tbl["low_variation"], "yes", "")
    res_tbl.columns = ["participant", "stress SD", "slope", "SE", "min. detectable (80%)", "p (shuffle)", "BH q",
                       "p (circular shift)", "BH q (circ.)", "mixed-model slope", "low stress variation"]
    p4 = {"p (shuffle)": "{:.4f}", "BH q": "{:.3f}", "p (circular shift)": "{:.4f}", "BH q (circ.)": "{:.3f}"}
    lines = [
        f"# E8: person-specific stress sensitivity ({source})", "", f"**{EXPLORATORY_LABEL}.** Descriptive and in-sample "
        "(nothing is predicted, so there is no train/test split). It describes associations in these data, not a "
        "causal effect of stress on sleep.", "",
        "## Design", "",
        "- For each participant, the within-person OLS slope of next-night SE on today's stress (SE points per stress "
        "level; negative = more stress goes with lower SE, the expected direction). Days with both values only.",
        f"- **Within-person permutation test** (primary, as specified): the person's stress values are shuffled among "
        f"their own days {n_perm:,} times; two-sided p. **Circular-shift test** (robustness): the stress series is "
        "rotated along the calendar (every non-zero shift, exact), which keeps the day-to-day autocorrelation of both "
        "series; a plain shuffle ignores that and can be too optimistic when both series drift slowly.",
        f"- **Benjamini-Hochberg** across the {n} participants (false-discovery rate 0.05), separately for each test. "
        "A BH q below 0.05 is called significant.",
        f"- **Stress variation:** the person's SD of stress on the analysed days, the number of levels used and the share "
        f"of days on the most common level. Participants with SD < {LOW_VARIATION_SD} stress levels are flagged "
        "'low stress variation' (a descriptive threshold fixed before looking at the slopes).",
        "- **Minimum detectable slope:** 2.8 x the slope's standard error (about 80% power at the 5% level, assuming "
        "independent errors, so it is optimistic when nights are autocorrelated). Compare it with plausible effects "
        "of a few tenths of an SE point per level.", "",
        "## How much does each person's stress vary?", "", _md(var_tbl, {"share on most common level": "{:.2f}",
                                                                        "mean stress": "{:.2f}", "SD": "{:.2f}",
                                                                        "min": "{:.0f}", "max": "{:.0f}"}), "",
        f"Across participants the stress SD ranges from {t['stress_sd'].min():.2f} to {t['stress_sd'].max():.2f} "
        f"(median {t['stress_sd'].median():.2f}); {len(low)} of {n} are flagged for low stress variation"
        + (f" ({', '.join(low['participant_id'])})" if len(low) else "") + ". "
        f"Their slopes are less precise: the minimum detectable slope ranges from "
        f"{t['min_detectable_slope_80pct'].min():.2f} to {t['min_detectable_slope_80pct'].max():.2f} SE points per level "
        f"(median {t['min_detectable_slope_80pct'].median():.2f}).", "",
        "## Results per participant", "", _md(res_tbl, p4), "",
        "## Summary", "",
        f"- **Significant after BH (shuffle test): {len(sig)} of {n}**"
        + (f" ({', '.join(sig['participant_id'])}; " + ", ".join(
            f"{r.participant_id}: {r.slope:+.2f}" for r in sig.itertuples()) + ")" if len(sig) else "") + ". "
        f"Nominal p < 0.05 before correction: {nominal} of {n} (about {ALPHA * n:.1f} expected by chance alone).",
        f"- **Significant after BH (circular-shift test): {len(sigc)} of {n}**"
        + (f" ({', '.join(sigc['participant_id'])})" if len(sigc) else "") + ".",
        f"- **Direction:** {neg} negative slopes and {pos} positive slopes out of {neg + pos} "
        f"(sign test p = {_binom_two_sided(neg, neg + pos):.2f}). "
        f"Among the significant ones: {int((sig['slope'] < 0).sum())} negative, {int((sig['slope'] > 0).sum())} positive.",
    ]
    adq = t[~t["low_variation"]]
    if len(adq) and len(low):
        lines.append(f"- **Sensitivity: BH among the {len(adq)} participants with adequate stress variation only:** "
                     f"{int((adq['q_bh_adequate_only'] < ALPHA).sum())} significant.")
    lines += ["", "## Comparison with the mixed model's random slopes", ""]
    if mm["structure"] is None:
        lines.append("The descriptive mixed model did not converge on these data, so no comparison is available.")
    else:
        lines += [
            f"Descriptive random-intercept{' + random-slope' if mm['structure'] == 'slope' else ''} model on all "
            "participants (`se_next ~ stress centred on the person's own mean`, in-sample):", "",
            f"- Average slope (fixed effect): {mm['fixed_slope']:+.3f} SE points per stress level.",
            f"- Random-slope SD: {mm['slope_sd']:.3f} SE points per stress level"
            + ("; the estimate is at the boundary (intercept-slope correlation {:+.2f} is degenerate): the model finds "
               "essentially no between-person spread in slopes.".format(mm["corr"]) if (
                   not np.isfinite(mm["corr"]) or abs(mm["corr"]) > 0.99 or mm["slope_sd"] < 0.1)
               else f"; intercept-slope correlation {mm['corr']:+.2f}."),
            f"- Spread of the per-person OLS slopes: SD {het['obs_sd']:.3f}, against a typical standard error of "
            f"{het['mean_se']:.3f} per person. Heterogeneity test across the {het['k']} people with a slope "
            f"(Cochran's Q = {het['q']:.1f}, p = {het['q_p']:.2f}); DerSimonian-Laird estimate of the real between-person "
            f"SD of slopes: {het['tau']:.3f}. The two analyses agree: the person-to-person differences in OLS slopes are "
            "no larger than their sampling noise." if het["q_p"] > 0.05 else
            f"- Spread of the per-person OLS slopes: SD {het['obs_sd']:.3f}, against a typical standard error of "
            f"{het['mean_se']:.3f} per person; heterogeneity test Q = {het['q']:.1f}, p = {het['q_p']:.3f}; "
            f"DerSimonian-Laird between-person SD {het['tau']:.3f}."]
        blup_sd = float(t["lmm_blup_slope"].std())
        lines.append(f"- The mixed model's person slopes have SD {blup_sd:.3f} (it shrinks every person towards the "
                     "average)" + (", so they are nearly identical" if blup_sd < 0.1 else "") + (
                         "; a rank correlation with the OLS slopes would not be informative."
                         if blup_sd < 0.1 else f"; rank correlation with the OLS slopes "
                         f"{t[['slope', 'lmm_blup_slope']].dropna().corr(method='spearman').iloc[0, 1]:.2f}."))
        if e6_slopes is not None and len(e6_slopes):
            sub = e6_slopes[(e6_slopes["model"] == "mixed_effects") & (e6_slopes["re_structure"] == "slope")]
            if len(sub):
                lines.append(f"- For reference, the pre-specified `mixed_effects` model in E6 (anchored target, random "
                             f"slope on `stress_dev`, refitted in each leave-one-participant-out fold) estimated a random-slope "
                             f"SD of {sub['slope_sd_per_stress_level'].mean():.3f} SE points per stress level on average "
                             f"(range {sub['slope_sd_per_stress_level'].min():.3f} to "
                             f"{sub['slope_sd_per_stress_level'].max():.3f}). The two are not directly comparable "
                             "(different target and per-fold refits) but are both small relative to the noise.")
    lines += ["", "## Limitations", "",
              "- Exploratory and not pre-declared. With 16 people and about 100 days each, a per-person test has little "
              "power for the effect sizes in E10 (see the minimum detectable slopes); 'not significant' means not enough "
              "evidence for that person, not 'no effect'.",
              "- Naive standard errors and the shuffle test assume exchangeable days. The circular-shift test is the "
              "autocorrelation-aware check; where the two disagree, trust the circular-shift result.",
              "- People with almost constant stress cannot show an effect whatever their true sensitivity; their "
              "non-significance says nothing about them.",
              "- Slopes describe association in these data; they are not causal effects, and the what-if curves of the "
              "main model describe the model, not causation."]
    return "\n".join(lines) + "\n"
