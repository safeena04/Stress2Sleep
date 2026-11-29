"""Before/after table of the key PMData numbers for the night-filter data-definition correction.

    python scripts/night_filter_before_after.py

Reads results/pmdata_before_night_filter/ (copy made before the re-run) and results/pmdata/ (after) plus the two SHAP
CSVs in results/figures_before_night_filter/ and results/figures/. Writes results/pmdata/night_filter_before_after.csv
and .md. Nothing is re-run.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402

R = config.RESULTS_DIR
BEFORE, AFTER = R / "pmdata_before_night_filter", R / "pmdata"
FIG_BEFORE, FIG_AFTER = R / "figures_before_night_filter", R / "figures"
E6_MODELS = ["personal_baseline", "ridge", "random_forest", "mlp", "hgb_monotone", "ensemble", "mixed_effects",
             "mixed_effects_anchored", "last_night"]


def _f(x, nd=3) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _csv(d: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(d / name)


def _text(d: Path, name: str) -> str:
    return (d / name).read_text(encoding="utf-8")


def _grab(pattern: str, text: str, group: int = 1, default=None):
    m = re.search(pattern, text, flags=re.S)
    return m.group(group) if m else default


def rows_for(d: Path, fig: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    add = lambda k, v: out.append((k, v))  # noqa: E731
    meta = json.loads(_text(d, "meta.json"))["data"]
    add("Data: labelled nights (16 participants)", f"{meta['labelled_nights']}")
    add("Data: mean SE / share of nights with SE < 85", f"{meta['se_mean']:.2f} / {100 * meta['poor_se_rate']:.1f}%")
    # E1
    e1 = _csv(d, "E1_benchmark.csv").set_index("model")["mae_mean"]
    for k, lab in [("Population mean", "E1 MAE: population mean"), ("Personal baseline (past nights)", "E1 MAE: personal baseline"),
                   ("Ridge, stress + baseline", "E1 MAE: ridge"), ("Boosting, monotone (main)", "E1 MAE: monotone boosting")]:
        add(lab, _f(float(e1[k])))
    # E5
    e5 = _csv(d, "E5_permutation_test.csv")
    for _, r in e5.iterrows():
        add(f"E5 stress-effect estimate / permutation p: {r['model']}", f"{r['observed_gain']:.3f} / {r['p_value']:.2f}")
    # E6
    comp = _csv(d, "E6_model_comparison.csv").set_index("model")["mae_mean"]
    base = float(comp["personal_baseline"])
    for m in E6_MODELS:
        if m in comp.index:
            lab = f"E6 pooled MAE: {m}" + (" (post-hoc)" if m == "mixed_effects_anchored" else "")
            add(lab, _f(float(comp[m])) + ("" if m == "personal_baseline" else f" ({float(comp[m]) - base:+.3f})"))
    s6 = _text(d, "E6_summary.md")
    add("E6 verdict", _grab(r"## Verdict\s+(.+?)\n", s6, default="-"))
    add("E6 Friedman p", _grab(r"Friedman test[^\n]*?p = ([0-9]+\.[0-9]+)", s6, default="-"))
    pw = _csv(d, "E6_pairwise_tests.csv")
    vb = pw[pw["family"].str.contains("vs personal_baseline")]
    better = int(((vb["p_holm"] < 0.05) & (vb["mean_mae_diff"] < 0)).sum())
    worse = int(((vb["p_holm"] < 0.05) & (vb["mean_mae_diff"] > 0)).sum())
    add("E6 models significantly better / worse than the baseline (Holm p < 0.05)", f"{better} / {worse}")
    # E7
    s7 = _text(d, "E7_summary.md")
    low = _grab(r"significantly lowered MAE \(main tier\): ([^\n]+)", s7, default="-")
    high = _grab(r"significantly raised MAE \(main tier\): ([^\n]+)", s7, default="-")
    cnt = lambda t: 0 if t.strip().startswith("none") else len([x for x in t.split(";") if x.strip()])  # noqa: E731
    add("E7 main-tier settings that significantly lowered / raised MAE", f"{cnt(low)} / {cnt(high)}")
    # E8
    e8 = _csv(d, "E8_per_participant.csv")
    ok = e8.dropna(subset=["slope"])
    add("E8 participants with a slope / significant after BH (shuffle, circular)",
        f"{len(ok)} / {int(e8['significant'].sum())}, {int(e8['significant_circular'].sum())}")
    add("E8 negative / positive slopes; mean slope (SE pts per stress level)",
        f"{int((ok['slope'] < 0).sum())} / {int((ok['slope'] > 0).sum())}; {ok['slope'].mean():+.3f}")
    # E9
    t9, w9 = _csv(d, "E9_tests.csv"), _csv(d, "E9_within_person.csv")
    s9 = _text(d, "E9_summary.md")
    add("E9 report after waking (share of days)", _grab(r"after\*\* the wake-up time on ([0-9.]+)%", s9, default="-") + "%")
    for key, name in [("A", "A: stress -> next-night SE"), ("B", "B: night's SE -> next-day stress")]:
        pr = t9[t9["direction"].str.startswith(key + ":") & t9["comparison"].str.endswith("ridge_controls_only")].iloc[0]
        sl = w9[w9["direction"].str.startswith(key + ":")].iloc[0]
        add(f"E9 {name}: MAE diff vs history only (Holm p)", f"{pr['mae_diff']:+.3f} (p = {pr['p_holm_primary']:.2f})")
        add(f"E9 {name}: within-person slope (95% CI)", f"{sl['beta']:+.3f} ({sl['ci_lo']:+.3f} to {sl['ci_hi']:+.3f})")
    # E10
    p10 = _csv(d, "E10_power.csv").set_index("target_gain")
    for g in (0.0, 0.25, 0.5):
        r = p10.loc[g]
        add(f"E10 power at true effect {g:g}", f"{int(r['n_detected'])}/{int(r['n_sims'])} = {r['power']:.2f}")
    s10 = _text(d, "E10_summary.md")
    add("E10 smallest effect with >= 80% power (grid)", _grab(r"Smallest effect detected[^:]*: ([0-9.]+) SE points", s10, default="none on grid"))
    # SHAP
    sh = pd.read_csv(fig / "shap_mean_abs.csv")
    for kind, nice in [("random_forest", "random forest"), ("ridge", "ridge")]:
        top = sh[sh["model"] == kind].sort_values("rank").head(3)
        add(f"SHAP top 3 features: {nice}", "; ".join(f"{r.label} ({r.mean_abs_shap:.2f})" for r in top.itertuples()))
    return out


def main():
    b, a = rows_for(BEFORE, FIG_BEFORE), rows_for(AFTER, FIG_AFTER)
    df = pd.DataFrame({"quantity": [k for k, _ in a], "before": [v for _, v in b], "after": [v for _, v in a]})
    df.to_csv(AFTER / "night_filter_before_after.csv", index=False)
    lines = ["| quantity | before | after |", "|---|---|---|"] + [f"| {r.quantity} | {r.before} | {r.after} |"
                                                              for r in df.itertuples()]
    md = "\n".join(lines) + "\n"
    (AFTER / "night_filter_before_after.md").write_text(md, encoding="utf-8")
    print(md)
    return df


if __name__ == "__main__":
    main()
