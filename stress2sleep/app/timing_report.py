"""Text summaries for E11 (timing audit) and E12 (equivalence test)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.timing_audit import ALIGNMENT_NAMES, ITEMS

LABEL = ("New pre-specified analysis (hypotheses and primary test written in NEXT_STEPS.md before any number was seen); "
         "describes associations in these data, not causal effects")


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("-" if pd.isna(v) else fmt.get(c, "{:.4f}").format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def e11_summary(res: dict, source: str = "pmdata") -> str:
    t, tests, imp, v = res["table"], res["tests"], res["importance"], res["verdict"]
    n_rows, n_p = int(t["n_rows"].iloc[0]), int(t["n_participants"].iloc[0])
    tab = t.copy()
    tab["alignment"] = tab["alignment"].map(lambda a: ALIGNMENT_NAMES.get(a, "personal baseline (no wellness inputs)"))
    tab = tab[["model", "alignment", "pooled_mae", "mean_participant_mae", "pooled_r2"]]
    tab.columns = ["model", "inputs", "pooled MAE", "mean per-participant MAE", "pooled R2"]
    prim = tests[tests["family"] == "primary"][["comparison", "mean_mae_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm"]].copy()
    prim.columns = ["ridge comparison", "MAE diff (later - A)", "CI lo", "CI hi", "Wilcoxon p", "Holm p (2 tests)"]
    sec = tests[tests["family"] == "secondary"][["model", "comparison", "mean_mae_diff", "ci_lo", "ci_hi", "wilcoxon_p",
                                                  "p_holm"]].copy()
    sec.columns = ["model", "comparison", "MAE diff", "CI lo", "CI hi", "Wilcoxon p", "Holm p (2 tests)"]
    ref = tests[tests["family"] == "reference"][["model", "comparison", "mean_mae_diff", "ci_lo", "ci_hi", "wilcoxon_p",
                                                  "p_holm"]].copy()
    ref.columns = ["model", "comparison", "MAE diff", "CI lo", "CI hi", "Wilcoxon p", "Holm p (3 tests per model)"]
    ip = imp.copy()
    ip["item"] = pd.Categorical(ip["item"], ITEMS, ordered=True)
    ip = ip.sort_values(["model", "mae_increase_mean"], ascending=[True, False])[["model", "item", "mae_increase_mean",
                                                                                 "mae_increase_sd"]]
    ip.columns = ["model", "item shuffled (under B)", "MAE increase", "SD over 10 repeats"]
    pr = {r["comparison"]: r for _, r in tests[tests["family"] == "primary"].iterrows()}
    base_ridge = {r["comparison"]: r for _, r in tests[(tests["family"] == "reference") & (tests["model"] == "ridge")].iterrows()}
    best_item = imp[imp["model"] == "ridge"].sort_values("mae_increase_mean", ascending=False).iloc[0]
    lines = [
        f"# E11: timing audit ({source})", "", f"**{LABEL}.**", "",
        "## Hypothesis and rule (from NEXT_STEPS.md)", "",
        "**H1.** Wellness inputs reported the morning AFTER a night make that night look more predictable than inputs reported "
        "the day BEFORE it. **Primary test:** ridge, paired Wilcoxon over participants of the per-participant MAE, B vs A and "
        "C vs A, Holm-adjusted over these two. H1 is supported only if at least one has Holm p < 0.05 and the later alignment "
        "has the lower mean per-participant MAE.", "",
        "## Verdict (H1)", "", f"**{v['sentence']}**", "",
        "## Design", "",
        f"The same night is predicted under three input alignments, scored on **identical rows**: {n_rows} nights from "
        f"{n_p} participants (nights for which the outcome and all three input sets exist; p12 and others with too few "
        "complete nights drop out). All alignments also get the personal baseline from earlier nights as a feature and as "
        "the anchor of the target; the personal baseline alone is the reference row. Leave-one-participant-out folds.", "",
        "- **A strict:** day e-1 fatigue, mood, readiness, soreness, stress (reported before the night).",
        "- **B morning-after:** day e items (reported after waking; sleep_quality and sleep_duration_h are NOT used).",
        "- **C base-paper style:** days e-3 to e of the same items plus the previous night's SE.", "",
        "**B and C use information that arrives after the night. They are audit models to measure how much the timing of the "
        "inputs matters; they are not forecasting models and must not be used to forecast.**", "",
        "## Results on the common rows", "", _md(tab), "",
        "### Primary test (ridge)", "", _md(prim, {"Wilcoxon p": "{:.4f}", "Holm p (2 tests)": "{:.4f}",
                                                 "Holm p (2 tests)": "{:.4f}"}), "",
        "Negative = the later alignment predicts the night better than the strict one. 95% participant-bootstrap CIs "
        "(2,000 resamples).", "",
        "### Secondary (not part of the verdict)", "", "Random forest, same comparisons:", "",
        _md(sec, {"Wilcoxon p": "{:.4f}", "Holm p (2 tests)": "{:.4f}"}), "",
        "Each alignment against the personal baseline alone (negative = the wellness inputs help):", "",
        _md(ref, {"Wilcoxon p": "{:.4f}", "Holm p (3 tests per model)": "{:.4f}"}), "",
        "Out-of-fold block permutation importance of each wellness item under B (MAE increase when the item is shuffled "
        "within the held-out participant's nights; larger = the model relies on it more):", "", _md(ip), "",
        "## Plain-language reading", "",
        f"- Ridge, B vs A: {pr['B vs A']['mean_mae_diff']:+.3f} SE points per participant (95% CI {pr['B vs A']['ci_lo']:+.3f} to "
        f"{pr['B vs A']['ci_hi']:+.3f}, Holm p = {pr['B vs A']['p_holm']:.3f}); C vs A: {pr['C vs A']['mean_mae_diff']:+.3f} "
        f"(CI {pr['C vs A']['ci_lo']:+.3f} to {pr['C vs A']['ci_hi']:+.3f}, Holm p = {pr['C vs A']['p_holm']:.3f}).",
        f"- Against the personal baseline alone, ridge with strict inputs (A) is {base_ridge['A vs personal baseline']['mean_mae_diff']:+.3f} "
        f"and with morning-after inputs (B) {base_ridge['B vs personal baseline']['mean_mae_diff']:+.3f} SE points per participant "
        "(Holm-adjusted p-values in the reference table).",
        f"- The wellness item the ridge relies on most under B is **{best_item['item']}** (MAE increase "
        f"{best_item['mae_increase_mean']:.3f} when shuffled); all other items matter less.", "",
        "## Limitations", "",
        f"- Only nights with every input set present are used ({n_rows}, fewer than the full data), so these MAEs are not "
        "comparable with E6; they are comparable across A, B, C and the baseline, which is the point.",
        "- Differences are small compared with the person-to-person spread; with this number of participants a tie means "
        "not enough evidence, not equality. The test is two-sided, but H1 is only counted as supported if the later "
        "alignment is the better one.",
        "- Item reports are single self-ratings; reports on day e are made after waking on about 95% of days (E9), so B "
        "mostly reflects how the person feels after the night, which is exactly what the audit is meant to expose.",
        "- Associations in these data, not causal effects."]
    return "\n".join(lines) + "\n"


def e12_summary(r: dict, e5_observed: float | None = None, source: str = "pmdata") -> str:
    concl = (f"**Equivalence within +-{r['bound']:g} SE points per stress level is concluded**: both one-sided p-values are below 0.05 "
             "and the 90% CI lies inside the bounds." if r["equivalent"] else
             f"**Equivalence within +-{r['bound']:g} is NOT shown** (TOST p = {r['p_tost']:.4f} >= 0.05; the 90% CI is not inside "
             "the bounds). This is not evidence that an effect exists, only that the data cannot exclude effects of that size.")
    lines = [
        f"# E12: equivalence test of the ridge stress effect ({source})", "", f"**{LABEL}.**", "",
        "## Question and rule (from NEXT_STEPS.md)", "",
        "Can the ridge stress effect under strict alignment (today's stress -> tonight's SE) be shown to be negligible? "
        f"Estimate: the E5 quantity, the out-of-fold ridge prediction of the SE gain if today's stress were one level lower, "
        f"averaged over nights with stress >= 2. Bounds +-{r['bound']:g} SE points per stress level (the smallest effect E10 "
        "detects with 80% power). Participant-cluster bootstrap (2,000 resamples of whole participants), 90% percentile CI, "
        "two one-sided bootstrap p-values, TOST p = the larger one.", "",
        "## Result", "",
        _md(pd.DataFrame([{"estimate": r["estimate"], "90% CI lo": r["ci90_lo"], "90% CI hi": r["ci90_hi"],
                           "lower bound": -r["bound"], "upper bound": r["bound"], "p lower (H0: effect <= -bound)": r["p_lower"],
                           "p upper (H0: effect >= +bound)": r["p_upper"], "TOST p": r["p_tost"]}]),
            {"p lower (H0: effect <= -bound)": "{:.4f}", "p upper (H0: effect >= +bound)": "{:.4f}", "TOST p": "{:.4f}",
             "lower bound": "{:+.2f}", "upper bound": "{:+.2f}"}), "",
        concl, "",
        f"Based on {r['n_nights']} nights with stress >= 2 from {r['n_participants']} participants. Bootstrap SD of the estimate "
        f"{r['boot_sd']:.3f}." + (f" The point estimate is the same quantity as the E5 ridge estimate ({e5_observed:.3f} in "
                                  "`E5_permutation_test.csv`)." if e5_observed is not None else ""), "",
        "## Limitations", "",
        "- The bootstrap resamples participants but does not refit the out-of-fold models, so the interval reflects which "
        "participants were evaluated, not the variability of model fitting. With 16 participants the CI is approximate.",
        "- The +-0.5 bound is the design sensitivity of E10 (a statement about what this study could detect), not a "
        "clinically established smallest effect of interest. A narrower bound could not be tested with this sample.",
        "- The estimate describes what the ridge model predicts for these data, not a causal effect of stress on sleep."]
    return "\n".join(lines) + "\n"
