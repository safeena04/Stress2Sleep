"""Text summaries for E14 (power simulation and the replication)."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL = ("Pre-specified replication (rules in NEXT_STEPS.md, section 'E14 (approved)', written before any LifeSnaps model was run); "
         "associations, not causal effects")


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if pd.isna(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def power_summary(res: dict, cal: dict) -> str:
    t = res["power"].copy()
    b = res["bound"]
    t["n_sims"] = t["n_sims"].astype(int).astype(str)
    t["n_detected"] = t["n_detected"].astype(int).astype(str)
    t.columns = ["effect beta (SE points, share 0 vs 1)", "simulated studies", "detected", "power", "CI lo", "CI hi", "mean estimated effect"]
    lines = [
        "# E14 step 0: calibrated power simulation (run before any LifeSnaps model)", "", f"**{LABEL}.**", "",
        "## Setup", "",
        f"- Calibrated on marginals only (no quantity involving tension and SE together), from the primary analysis set of {cal['n_participants']} participants "
        f"({int(cal['night_counts'].sum())} eligible nights; night counts per participant as observed): mean SE {cal['se_mean']:.1f}, between-person SD "
        f"{cal['se_between_sd']:.2f}, within-person SD {cal['se_within_sd']:.2f}, lag-1 autocorrelation {cal['se_lag1']:.2f}; person-level mean tension share "
        f"resampled from the observed distribution (mean {np.mean(cal['person_share']):.2f}), answers per day as observed, day-level share lag-1 autocorrelation "
        f"{cal['share_lag1']:.2f} and within-person SD {cal['share_within_sd']:.2f} matched by the persistence parameters rho = {res['rho']:.1f}, kappa = {res['kappa']:.2f}.",
        f"- Test: the pre-specified ridge effect with the one-sided within-person permutation test (alpha 0.05), {res['n_perm']} permutations, "
        f"{res['n_sims']} simulated studies per beta, the same data seeds for every beta; beta = the SE gain from tension share 0 to 1.", "",
        "## Result", "", _md(t, {"power": "{:.2f}", "CI lo": "{:.2f}", "CI hi": "{:.2f}", "effect beta (SE points, share 0 vs 1)": "{:g}"}), "", ]
    fp = res["power"][res["power"]["beta"] == 0.0]
    if len(fp):
        r = fp.iloc[0]
        lines += [f"False-positive rate at beta = 0: {int(r['n_detected'])} of {int(r['n_sims'])} ({r['power']:.2f}); expected about 0.05 with only "
                  f"{int(r['n_sims'])} studies this is a rough check.", ""]
    if b["bound"] is None:
        lines += [f"**No effect up to {res['power']['beta'].max():g} SE points reached 80% power; the bound cannot be set from this grid.**"]
    else:
        lines += [f"**The effect detected with 80% power is {b['beta_exact']:.3f} SE points (linear interpolation of the power curve); rounded up to the next "
                  f"0.05 this gives the TOST bound = {b['bound']:.2f} SE points (tension share 0 vs 1).**"]
    lines += ["", "## Limitations", "",
              "- Real missing days and unequal gaps are not simulated, so the true power is somewhat lower and the bound somewhat optimistic.",
              "- The effect is assumed linear, the same for everyone and acting on the previous day's share only. Associations, not causal effects."]
    return "\n".join(lines) + "\n"


def e14_summary(res: dict, steps: pd.DataFrame, dedupe: dict, sens: pd.DataFrame, bound: float) -> str:
    c, f, perm, tost, v = res["cmp_ridge"], res["cmp_rf"], res["perm"], res["tost"], res["verdict"]
    holm = res["holm"]
    prim = pd.DataFrame([{"model": "ridge (tension share on day D-1 + baseline)", "pooled MAE": c["pooled_mae_model"],
                          "mean per-participant MAE": c["mean_participant_mae_model"],
                          "diff vs baseline": c["mae_diff_model_minus_baseline"], "95% CI": f"{c['ci_lo']:+.3f} to {c['ci_hi']:+.3f}",
                          "Wilcoxon p": c["wilcoxon_p"]},
                         {"model": "random forest (same inputs)", "pooled MAE": f["pooled_mae_model"], "mean per-participant MAE": f["mean_participant_mae_model"],
                          "diff vs baseline": f["mae_diff_model_minus_baseline"], "95% CI": f"{f['ci_lo']:+.3f} to {f['ci_hi']:+.3f}", "Wilcoxon p": f["wilcoxon_p"]},
                         {"model": "personal baseline only", "pooled MAE": c["pooled_mae_baseline"], "mean per-participant MAE": c["mean_participant_mae_baseline"],
                          "diff vs baseline": np.nan, "95% CI": "-", "Wilcoxon p": np.nan}])
    st = steps.copy()
    lines = [
        "# E14: LifeSnaps replication", "", f"**{LABEL}.**", "",
        "## Verdict (H1)", "", f"**{v['sentence']}**", "",
        "## Selection (participants and nights lost at every step)", "", _md(st), "",
        f"De-duplication of the hourly file: {dedupe['extra_rows_dropped']} extra rows over {dedupe['duplicated_keys']} duplicated (id, date, hour) keys dropped (first row "
        f"kept); {dedupe['keys_identical_in_all_columns']} keys were identical in every column and {dedupe['keys_with_a_sema_answer']} contained a SEMA answer, so no tension value "
        "is affected.", "",
        "## Primary analysis (analysis set: participants with >= 20 eligible nights)", "",
        f"{c['n_participants']} participants, {c['n_nights']} nights, identical rows for every model. Leave-one-participant-out.", "",
        _md(prim, {"pooled MAE": "{:.3f}", "mean per-participant MAE": "{:.3f}", "diff vs baseline": "{:+.3f}", "Wilcoxon p": "{:.4f}"}), "",
        "Primary test: ridge vs the personal baseline, two-sided paired Wilcoxon over participants on per-participant MAE (negative difference = ridge better).", "",
        "### Secondary (Holm over 2)", "",
        _md(pd.DataFrame([{"test": "random forest vs personal baseline (Wilcoxon)", "raw p": f["wilcoxon_p"], "Holm p": holm[0]},
                          {"test": f"ridge stress effect, within-person permutation test (one-sided, {perm['n_perm']} permutations)",
                           "raw p": perm["p_one_sided"], "Holm p": holm[1]}]), {"raw p": "{:.4f}", "Holm p": "{:.4f}"}), "",
        f"The ridge effect (predicted SE with tension share 0 minus predicted SE with share 1) is {perm['observed']:+.3f} SE points; the permutation null has mean "
        f"{perm['null_mean']:+.3f} (SD {perm['null_sd']:.3f}).", "",
        "### TOST equivalence of the ridge effect", "",
        _md(pd.DataFrame([{"estimate": tost["estimate"], "90% CI lo": tost["ci90_lo"], "90% CI hi": tost["ci90_hi"], "bound": bound,
                           "p lower": tost["p_lower"], "p upper": tost["p_upper"], "TOST p": tost["p_tost"]}]),
            {"estimate": "{:+.3f}", "90% CI lo": "{:+.3f}", "90% CI hi": "{:+.3f}", "bound": "{:.2f}", "p lower": "{:.4f}", "p upper": "{:.4f}", "TOST p": "{:.4f}"}), "",
        (f"**Equivalence within +-{bound:.2f} SE points (tension share 0 vs 1) is concluded** (both one-sided p < 0.05; the 90% CI lies inside the bounds)."
         if tost["equivalent"] else
         f"**Equivalence within +-{bound:.2f} SE points is NOT shown** (TOST p = {tost['p_tost']:.4f}); this is not evidence of an effect, only that the data cannot "
         "exclude effects of that size. The bound is the effect detected with 80% power in the pre-run power simulation."), "",
        (f"Caution on the interval: the cluster bootstrap resamples participants but keeps the out-of-fold models fixed, so its CI "
         f"({tost['ci90_hi'] - tost['ci90_lo']:.3f} wide) mainly reflects how little the effect varies between nights and understates the uncertainty. "
         f"As a rough post-hoc cross-check (not pre-specified), the spread of the permutation null (SD {perm['null_sd']:.2f}) gives "
         f"{tost['estimate'] - 1.645 * perm['null_sd']:+.2f} to {tost['estimate'] + 1.645 * perm['null_sd']:+.2f}, which "
         + ("also lies inside" if (tost['estimate'] - 1.645 * perm['null_sd'] > -bound and tost['estimate'] + 1.645 * perm['null_sd'] < bound) else "does NOT lie inside")
         + f" +-{bound:.2f}."), "",
        "## Sensitivity analyses (reported, not part of the verdict)", "", _md(sens, {"diff vs baseline": "{:+.3f}", "Wilcoxon p": "{:.4f}",
                                                                                      "effect": "{:+.3f}", "90% CI lo": "{:+.3f}", "90% CI hi": "{:+.3f}"}), "",
        "The same-day run is labelled an audit: with the evidence that row D is the night ending on D, answers on day D come after that night.", "",
        "## Limitations", "",
        "- Without start times, long daytime sleeps inside the 180-960 minute window cannot be detected; the 18:00-06:00 rule of PMData cannot be applied.",
        "- Tension is a binary SEMA flag aggregated to a share of 1-3 answers per day; the effect unit is 'share 0 vs 1', not comparable with PMData's 1-5 scale.",
        "- Many days are missing (watch wear, prompt compliance); participants are very unbalanced; the sample is small and the TOST bound comes from a power simulation "
        "that does not simulate missing days.",
        "- Associations in these data, not causal effects."]
    return "\n".join(lines) + "\n"
