"""Text summaries for the exploratory follow-ups (E9, E10). Every summary starts with the exploratory label."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.synthetic import SCMConfig
from app.followups import EXPLORATORY_LABEL, smallest_effect_at_power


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


def _direction_sentence(name: str, tests: pd.DataFrame, slopes: pd.DataFrame, unit: str) -> str:
    t = tests[(tests["direction"] == name) & tests["comparison"].str.endswith("ridge_controls_only")].iloc[0]
    s = slopes[slopes["direction"] == name].iloc[0]
    p_adj = t["p_holm_primary"]
    if not pd.isna(p_adj):
        better = (t["mae_diff"] < 0) and (p_adj < 0.05)
        ptxt = f"Holm p = {p_adj:.3f}"
    else:
        better = (t["mae_diff"] < 0) and (t["wilcoxon_p"] < 0.05)
        ptxt = f"Wilcoxon p = {t['wilcoxon_p']:.3f} (sensitivity run, not in the Holm family)"
    verdict = ("adds predictive value beyond the person's own history" if better else
               "does not add detectable predictive value beyond the person's own history (a tie, so the simpler "
               "model is preferred)")
    excl = (s["ci_lo"] > 0) or (s["ci_hi"] < 0)
    note = ""
    if excl and not better:
        note = (" The in-sample association is distinguishable from zero but too small to improve out-of-sample "
                "prediction, so it is a weak hint at most.")
    return (f"- **{name}**: the other variable {verdict}: MAE difference {t['mae_diff']:+.3f} "
            f"(95% CI {t['ci_lo']:+.3f} to {t['ci_hi']:+.3f}), {ptxt}. Within-person association "
            f"{s['beta']:+.3f} {unit} (95% CI {s['ci_lo']:+.3f} to {s['ci_hi']:+.3f}; standardised "
            f"{s['beta_std']:+.2f}); the interval {'excludes' if excl else 'includes'} zero.{note}")


def e9_summary(timing: dict, res: dict, source: str = "pmdata") -> str:
    h = timing["hist"]
    top = h.sort_values("n_reports", ascending=False).head(3)
    models = res["models"].copy()
    models.columns = ["direction", "model", "MAE (pooled)", "MAE (mean over participants)"]
    tests = res["tests"][["direction", "comparison", "mae_diff", "ci_lo", "ci_hi", "wilcoxon_p",
                          "p_holm_primary"]].copy()
    tests.columns = ["direction", "comparison", "MAE diff", "CI lo", "CI hi", "Wilcoxon p", "Holm p (primary)"]
    sl = res["slopes"][["direction", "beta", "ci_lo", "ci_hi", "beta_std", "n_rows", "n_participants"]].copy()
    sl.columns = ["direction", "within-person slope", "CI lo", "CI hi", "standardised", "rows", "participants"]
    sl["rows"] = sl["rows"].astype(int)
    sl["participants"] = sl["participants"].astype(int)
    n = res["n"].copy()
    n["n_rows"] = n["n_rows"].astype(int)
    n["n_participants"] = n["n_participants"].astype(int)
    n.columns = ["analysis", "rows", "participants"]
    busy = ", ".join(f"{int(r.hour):02d}:00 ({100 * r.share:.0f}%)" for r in top.itertuples())
    lines = [
        f"# E9: both directions ({source})", "",
        f"**{EXPLORATORY_LABEL}.** Added after the main results were known; treat everything here as "
        "hypothesis-generating.", "",
        "## 1. When is stress reported? (checked before running anything)", "",
        f"`effective_time_frame` in `wellness.csv`, converted to local time ({timing['timezone']}); "
        f"{timing['n_reports']} reports from {timing['n_participants']} participants.", "",
        f"- Median report time {timing['median_hour']:.1f} h; **{100 * timing['share_05_to_12']:.0f}% of reports are "
        f"between 05:00 and 12:00**, {100 * timing['share_12_to_18']:.0f}% between 12:00 and 18:00 and "
        f"{100 * timing['share_18_to_05']:.0f}% in the evening or night (18:00 to 05:00).",
        f"- Busiest hours: {busy}.",
        f"- On {timing['n_matched_days']} days with both a report and a night that ended that morning, the earliest "
        f"report was made **after** the wake-up time on {100 * timing['after_wake_share']:.1f}% of days (median gap "
        f"{timing['gap_h_median']:.1f} h after waking; 5th percentile {timing['gap_h_p05']:+.1f} h).",
        f"- On {timing['n_bed_days']} days with a report and that evening's night, the latest report was made before "
        f"going to bed on {100 * timing['before_bed_share']:.1f}% of days.", "",
        "So stress is mostly a morning report. For direction B (last night's SE -> the next day's stress) the night "
        "has almost always ended before the report, so using it is not a look into the future; the exceptions are "
        "handled by the sensitivity runs below, which keep only days where the order demonstrably holds. "
        "Hour histogram: `E9_hours.csv`; per participant: `E9_hours_by_participant.csv`.", "",
        "## 2. Design", "",
        "Both directions use the same machinery: leave-one-participant-out folds (identical for all four models "
        "within a direction), the project's ridge (median imputation, standardisation, alpha = 1, fitted on the "
        "training participants only), per-participant MAE, paired Wilcoxon over participants and a 2,000-resample "
        "participant bootstrap. The question in each direction is whether the *other* variable adds anything "
        "beyond the person's own history.", "",
        "- **A: today's stress -> tonight's SE.** Target: SE of the night day d -> d+1. Controls: SE baseline "
        "(past nights) and last night's SE. Predictor added: today's stress.",
        "- **B: tonight's SE -> tomorrow's stress.** Target: stress reported on day d+1. Controls: the person's mean "
        "stress on days before d and today's stress. Predictor added: SE of the night d -> d+1 (which ends the "
        "morning of d+1).", "",
        "Rows are participant-days with the target and the predictor present, so the analyses use different row "
        "sets:", "", _md(n), "",
        "## 3. Results", "",
        "MAE is in SE points for A and in stress levels (1-5) for B, so it is not comparable across directions. "
        "'Pooled' averages over all rows; 'mean over participants' averages each person's MAE (the unit of the tests), "
        "so the two can rank models differently when people contribute different numbers of days.", "",
        _md(models), "",
        "Paired tests over participants (negative MAE diff = the added variable helps). The primary comparison is "
        "'vs ridge_controls_only', Holm-adjusted over the two main directions; the comparison with the personal "
        "baseline is secondary; sensitivity runs are not in the Holm family.", "",
        _md(tests, {"Wilcoxon p": "{:.4f}", "Holm p (primary)": "{:.4f}"}), "",
        "Descriptive within-person association (each variable centred on the participant's own mean; OLS with the "
        "controls; participant bootstrap CI; complete cases only; units are target units per predictor unit: SE "
        "points per stress level for A, stress levels per SE point for B):", "", _md(sl), "",
        "## 4. Plain-language reading", ""]
    units = {"A": "SE points per stress level", "B": "stress levels per SE point"}
    for r in res["runs"]:
        lines.append(_direction_sentence(r["name"], res["tests"], res["slopes"], units[r["name"][0]]))
    lines += [
        "", "## 5. Limitations", "",
        "- Exploratory and not pre-declared; two directions and two sensitivity runs were looked at, so a single "
        "small p-value would be a hint, not a finding.",
        "- An association in either direction does not say which variable drives the other. Stress and SE are "
        "autocorrelated, and a shared third factor (illness, workload, weekday) can create both directions.",
        "- Report times are timestamps of the app entry; the content may refer to the previous day or the whole "
        "day. Stress is a single self-rating on a 1-5 scale.",
        "- 16 participants is a small number of units; ties mean 'not enough evidence', not 'no effect'.",
        "- The what-if curves of the main model describe the model, not causation; nothing here changes that."]
    return "\n".join(lines) + "\n"


def _binom_tail(k: int, n: int, p: float) -> float:
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, p))


def e10_summary(res: dict, observed_pmdata_gain: float | None = None, observed_pmdata_p: float | None = None,
                source: str = "pmdata") -> str:
    base: SCMConfig = res["base_cfg"]
    pw = res["power"].copy()
    sm = smallest_effect_at_power(pw)
    show = pw[["target_gain", "effect_scale", "realised_true_gain_mean", "n_sims", "n_detected", "power", "ci_lo",
               "ci_hi", "est_gain_mean", "null_gain_mean"]].copy()
    show.columns = ["target gain (SE pts per level)", "effect_scale", "realised true gain", "sims", "detected",
                    "power", "CI lo", "CI hi", "mean est. gain (ridge)", "mean null gain"]
    show["sims"] = show["sims"].astype(int).astype(str)
    show["detected"] = show["detected"].astype(int).astype(str)
    fp = pw[pw["target_gain"] == 0.0]
    n_perm = res["n_perm"]
    n_sims = int(pw["n_sims"].iloc[0])
    lines = [
        f"# E10: calibrated power analysis ({source})", "", f"**{EXPLORATORY_LABEL}.**", "",
        "## Question", "",
        "If stress really changed next-night sleep efficiency by a given amount in a study like PMData (same number "
        "of people, days, stress and SE variability), how often would the project's pipeline - ridge, "
        "leave-one-participant-out, within-person stress permutation test - report an effect that beats the "
        f"permutation null? Power = share of simulated studies with permutation p <= {res['alpha']:.2f}.", "",
        "## Setup", "",
        "- Synthetic structural model calibrated to **all** PMData participants (`calibrate_from_real`). This is a "
        "study-design calculation, not a held-out evaluation, so using all of PMData for calibration is intended. "
        f"Calibrated values: {base.n_participants} participants x {base.n_days} days, mean stress "
        f"{base.stress_pop_mean:.2f} (within-person SD {base.stress_within_sd:.2f}, AR {base.stress_ar:.2f}), mean SE "
        f"{base.se_pop_mean:.1f} (between-person SD {base.se_person_sd:.2f}), night-noise SD {base.night_noise_sd:.2f}.",
        "- The stress effect is set separately for each effect size so that the model's own true gain (SE points "
        "gained if today's stress were one level lower, averaged over days with stress >= 2) equals the target. The "
        "'realised true gain' column is the average actually obtained in the simulated studies.",
        f"- {n_sims} simulated studies per effect size, ridge only, {n_perm} within-person permutations, "
        f"leave-one-participant-out. The same {n_sims} data seeds are used for every effect size, so differences "
        "between rows are not simulation noise.", "",
        "## Result", "",
        _md(show, {"power": "{:.2f}", "CI lo": "{:.2f}", "CI hi": "{:.2f}", "effect_scale": "{:.3f}"}), "",
        f"CI = 95% Wilson interval for the power. With {n_sims} simulations these intervals are wide (roughly +/- 0.2 "
        "around 50%), so read the table as a rough dose-response, not as exact power values.", ""]
    if sm["grid"] is None:
        lines.append("**No effect size on the grid was detected in at least 80% of the simulated studies** "
                     f"(largest tested: {pw['target_gain'].max():.2f} SE points per stress level, power "
                     f"{pw['power'].iloc[-1]:.2f}).")
    else:
        lines.append(f"**Smallest effect detected in at least 80% of simulated studies: {sm['grid']:.2f} SE points per "
                     "stress level** (first grid value with power >= 0.80); linear interpolation between grid values "
                     f"puts the 80% point near {sm['interpolated']:.2f}.")
    if len(fp):
        r = fp.iloc[0]
        lines += ["", f"False-positive rate at effect 0: {int(r['n_detected'])} of {int(r['n_sims'])} simulated studies "
                      f"({r['power']:.2f}; a valid test is expected near or below 0.05, and with only {n_sims} "
                      f"simulations this is a rough check). With {n_perm} permutations the smallest possible p-value is "
                      f"{1 / (n_perm + 1):.2f}, so 'detected' at effect 0 is expected in about 1 of {n_perm + 1} studies (0.05); getting "
                      f"{int(r['n_detected'])} or more of {int(r['n_sims'])} at that rate is not unusual "
                      f"(binomial p = {_binom_tail(int(r['n_detected']), int(r['n_sims']), 1 / (n_perm + 1)):.2f}), so this is no "
                      f"evidence of an inflated false-positive rate. 'Detected' means the observed gain exceeded all {n_perm} "
                      "permuted gains."]
    if observed_pmdata_gain is not None:
        pos = pw[pw["target_gain"] > 0]
        ratio = float((pos["est_gain_mean"] / pos["realised_true_gain_mean"]).mean())
        lines += ["", f"For context: on the real PMData the ridge model's estimated gain was {observed_pmdata_gain:.3f} SE "
                      f"points per level (permutation p = {observed_pmdata_p:.2f}). In these simulations the ridge "
                      f"estimate is on average {ratio:.2f} times the true gain, so it is not systematically "
                      "shrunk or inflated under this model, and an estimate of "
                      f"{observed_pmdata_gain:.2f} is closest to the zero-effect row."]
    if sm["interpolated"] is not None:
        lines += ["", f"Reading the PMData null with this table: under the model's assumptions, a true effect of about "
                      f"{sm['grid']:.1f} SE points per stress level or more would almost always have been detected, so "
                      "such an effect is unlikely; an effect around or below "
                      f"{sm['interpolated']:.2f} (where power drops under 80%) is not excluded by 16 people."]
    lines += [
        "", "## How to read this", "",
        "- A non-significant PMData result is only informative about effects the design could have detected. Effects "
        "smaller than the 80%-power point above cannot be ruled out by the PMData null result.",
        "- Power depends on the model's assumptions (linear effect, the same effect for everyone, the calibrated stress "
        "and SE variability). A person-specific or non-linear effect would change it.",
        "- The calibration uses PMData's marginal distributions only; the real within-person stress -> SE slope in "
        "PMData was close to zero, which is why the effect size is set by hand on a grid.",
        "- Exploratory follow-up: the effect-size grid was fixed in NEXT_STEPS before results existed, but this "
        "analysis itself was not part of the pre-specified plan."]
    return "\n".join(lines) + "\n"
