"""Text summary of E13 (MMASH sanity check)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.mmash import MEASURES, PRIMARY

LABEL = ("Exploratory, between-person sanity check (one night per participant); pre-specified in NEXT_STEPS.md before any "
         "MMASH analysis was run; associations, not causal effects, not a forecasting model")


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


def e13_summary(res: dict, path: str = "") -> str:
    c, t, allu = res["correlations"], res["table"], res["all_users"]
    prim = c[c["role"] == "primary"].iloc[0]
    sec = c[c["role"] == "secondary"].copy()
    no_night = allu.loc[allu["sleep_efficiency"].isna(), "user"].tolist()
    miss = {col: allu.loc[allu["sleep_efficiency"].notna() & allu[col].isna(), "user"].tolist()
            for col in ["dsi", "stai_state", "stai_trait", "cortisol_before_sleep", "hrv_rmssd_median"]}
    tab = c.copy()
    tab["measure"] = tab["measure"] + np.where(tab["role"] == "primary", " (primary)", "")
    tab["n"] = tab["n"].astype(int).astype(str)
    tab["95% CI"] = [f"{lo:+.2f} to {hi:+.2f}" if np.isfinite(lo) else "-" for lo, hi in zip(tab["ci_lo"], tab["ci_hi"])]
    tab = tab[["measure", "n", "rho", "95% CI", "p_one_sided_less", "p_two_sided", "p_holm", "expected", "mdr_80pct_two_sided"]]
    tab.columns = ["measure", "n", "Spearman rho", "95% bootstrap CI", "one-sided p (rho < 0)", "two-sided p",
                   "Holm p (secondary family of 4)", "expected direction", "min. detectable |rho| (80% power, two-sided)"]
    se = t["sleep_efficiency"]
    v = res["verdict"]["sentence"]
    lines = [
        "# E13: MMASH sanity check", "", f"**{LABEL}.**", "",
        "## Question and rule (from NEXT_STEPS.md)", "",
        "**H1:** across participants, a higher Daily Stress Inventory score goes with lower actigraphic sleep efficiency (negative "
        "Spearman correlation). **H1 is supported only if the one-sided p < 0.05 with rho < 0.** Secondary (Holm over 4, not in the "
        "verdict): STAI state and trait anxiety, before-sleep cortisol, daytime HRV (median 5-minute RMSSD before bedtime).", "",
        "## Verdict (H1)", "", f"**{v}**", "",
        "## Data", "",
        f"- MMASH, `{path}`; files used: user_info, sleep, questionnaire, saliva, RR. {res['n_users']} users, "
        f"{res['n_with_night']} with a night in `sleep.csv` (in bed 18:00-06:00)"
        + (f"; excluded for having no night: {', '.join(no_night)}" if no_night else "") + ".",
        f"- Outcome: sleep efficiency of the night = 100 x total sleep time / minutes in bed over the in-bed periods of that night "
        f"(mean {se.mean():.1f}%, SD {se.std():.1f}, range {se.min():.1f} to {se.max():.1f}).",
        "- Only measures taken before the sleep: Daily Stress Inventory and STAI from the questionnaire, the 'before sleep' saliva "
        "sample, RR intervals before the in-bed time. The 'wake up' saliva sample, the morning PANAS items, MEQ and PSQI are not used. "
        "`questionnaire.csv` has no timestamp, so 'before the sleep' for the questionnaires rests on the dataset's design and cannot be "
        "checked from the files."]
    for col, users in miss.items():
        if users:
            lines.append(f"- Missing {col}: {', '.join(users)}.")
    lines += ["", "## Results (between-person Spearman correlations with sleep efficiency)", "",
              _md(tab, {"one-sided p (rho < 0)": "{:.3f}", "two-sided p": "{:.3f}", "Spearman rho": "{:+.3f}",
                        "Holm p (secondary family of 4)": "{:.3f}", "min. detectable |rho| (80% power, two-sided)": "{:.2f}"}), "",
              "## Minimum detectable correlation", "",
              f"With n = 22 people, a Spearman correlation must be at least about **|rho| = {res['mdr_n22_one_sided']:.2f}** to be "
              f"detected with 80% power by the one-sided primary test at alpha = 0.05 (**{res['mdr_n22_two_sided']:.2f}** for a "
              f"two-sided test). With the {res['n_with_night']} people who have a night the figures are "
              f"{prim['mdr_80pct_one_sided']:.2f} and {prim['mdr_80pct_two_sided']:.2f}. Fisher z with the Fieller variance factor "
              "for Spearman. Smaller associations, including moderate ones, cannot be detected with this sample, so a non-significant "
              "result is not evidence of no association.", "",
              "## Plain-language reading", "",
              f"- Primary: rho = {prim['rho']:+.2f} (95% CI {prim['ci_lo']:+.2f} to {prim['ci_hi']:+.2f}, n = {int(prim['n'])}); "
              f"one-sided p = {prim['p_one_sided_less']:.3f}, two-sided p = {prim['p_two_sided']:.3f}. "
              + ("The direction is negative, as hypothesised, " if prim["rho"] < 0 else "The direction is not negative, ")
              + ("and it reaches the pre-specified threshold." if res["verdict"]["supported"] else
                 "but the pre-specified threshold is not reached." if prim["rho"] < 0 else "so the hypothesis is not supported."),
              "- Secondary measures (reported only): "
              + "; ".join(f"{r['measure']} rho = {r['rho']:+.2f} (Holm p = {r['p_holm']:.2f})" for _, r in sec.iterrows()) + ".",
              "", "## Limitations", "",
              "- Between-person, one night per participant, healthy adults monitored for 24 hours: it says nothing about whether stress "
              "changes sleep within a person from day to day (the PMData question), and nothing about forecasting.",
              "- A very small sample; correlations of this size are unstable (see the bootstrap CI). The hypothesis was fixed in advance, "
              "the secondary family is corrected with Holm, and no other measures or windows were tried.",
              "- Sleep efficiency is the actigraph's estimate; questionnaire timing cannot be verified from the files; HRV is a "
              "daytime summary that includes movement and exercise (median of 5-minute segments to limit this).",
              "- Associations in these data, not causal effects."]
    return "\n".join(lines) + "\n"
