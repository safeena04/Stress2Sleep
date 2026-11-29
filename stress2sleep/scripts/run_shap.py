"""SHAP explanations of the PMData random forest (TreeExplainer) and ridge (LinearExplainer).

    python scripts/run_shap.py

Both models are fitted on ALL PMData participants with the E6 settings (feature set stress_baseline) and explained
on the same rows. This is a descriptive explanation of the fitted models: it describes the model, not causation.
Writes only NEW files: results/figures/shap_*.png|pdf, results/figures/shap_mean_abs.csv,
results/pmdata/SHAP_block_comparison.csv and results/pmdata/SHAP_summary.md. Existing results are not touched.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, shap_explain as S  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.features import build_features, labelled  # noqa: E402

BLOCK_SHORT = {"today_stress_features": "today's stress features", "yesterday_stress": "yesterday's stress",
               "personal_se_baseline": "personal SE baseline", "context": "other context"}


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(("-" if pd.isna(r[c]) else fmt.get(c, "{:.3f}").format(r[c]))
                                     if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def comparison_paragraph(blocks: pd.DataFrame, tables: dict) -> str:
    """One short, data-driven paragraph comparing SHAP with the block permutation importance."""
    parts = []
    same = all((g["rank_shap"] == g["rank_permutation"]).all() for _, g in blocks.groupby("model"))
    order = {m: " > ".join(BLOCK_SHORT[b] for b in g.sort_values("rank_permutation")["block"])
             for m, g in blocks.groupby("model")}
    if same:
        parts.append("At block level the two methods rank the inputs identically for both models "
                     f"(random forest: {order['random_forest']}; ridge: {order['ridge']}).")
    else:
        parts.append("At block level the two methods rank the inputs differently "
                     f"(permutation, random forest: {order['random_forest']}; ridge: {order['ridge']}; see the table).")
    rf = blocks[blocks["model"] == "random_forest"].set_index("block")
    learned = rf["shap_block_mean_abs"]
    if learned.get("today_stress_features", 0) > learned.get("personal_se_baseline", 0):
        parts.append("The baseline block only comes first because shuffling it also shuffles the baseline the target is "
                     "anchored to; if only the part the model learns is counted (the first SHAP column), today's stress "
                     f"features ({learned['today_stress_features']:.2f} SE points mean |SHAP|) carry more of the learned "
                     f"signal than the baseline feature ({learned['personal_se_baseline']:.2f}), but both are small next to "
                     "the typical error of about 2 SE points.")
    tops = {m: t.iloc[0]["label"] for m, t in tables.items()}
    top_stress = {m: t[t["block"] == "today_stress_features"].iloc[0]["label"] for m, t in tables.items()}
    parts.append(f"Within the stress features the models disagree on which single feature matters most "
                 f"({MODELS_NICE['random_forest']}: {top_stress['random_forest'].lower()}; {MODELS_NICE['ridge']}: "
                 f"{top_stress['ridge'].lower()}); the stress features overlap heavily (for example the z-score is the deviation from one's own average divided by "
                 "a person-specific SD), so the credit is split differently by each model, feature-level ranks "
                 "are unstable and the block-level comparison is the more trustworthy one.")
    return " ".join(parts)


MODELS_NICE = S.MODELS


def main():
    out_fig = config.RESULTS_DIR / "figures"
    out_pm = config.RESULTS_DIR / "pmdata"
    out_fig.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    feats = labelled(build_features(pmdata_loader.load_pmdata()))
    models = S.fit_models(feats)
    tables, blocks, results = {}, [], {}
    for kind, m in models.items():
        res = S.compute_shap(m, feats)
        results[kind] = res
        tables[kind] = S.mean_abs_table(res, kind)
        blocks.append(S.block_comparison(m, feats, res, kind))
        for fig, stem in [(S.beeswarm_figure(res), f"shap_beeswarm_{kind}"),
                          (S.bar_figure(tables[kind]), f"shap_bar_{kind}")]:
            for p in S.save_figure(fig, out_fig, stem):
                print("wrote", p.name)
            plt.close(fig)
    allt = pd.concat(tables.values(), ignore_index=True)
    allt.round(5).to_csv(out_fig / "shap_mean_abs.csv", index=False)
    blk = pd.concat(blocks, ignore_index=True)
    blk.round(5).to_csv(out_pm / "SHAP_block_comparison.csv", index=False)

    n, p_ = len(feats), feats["participant_id"].nunique()
    top = {k: t.head(5)[["rank", "label", "mean_abs_shap", "share_of_total"]].rename(
        columns={"label": "feature", "mean_abs_shap": "mean |SHAP|", "share_of_total": "share"}) for k, t in tables.items()}
    bt = blk[["model", "block", "shap_block_mean_abs", "shap_block_mean_abs_with_anchor", "permutation_mae_increase",
              "rank_shap", "rank_permutation"]].copy()
    bt["block"] = bt["block"].map(BLOCK_SHORT)
    bt["model"] = bt["model"].map(S.MODELS)
    bt.columns = ["model", "block", "SHAP, learned part", "SHAP, incl. baseline anchor", "permutation MAE increase",
                  "rank SHAP (baseline incl. anchor)", "rank permutation"]
    bt["rank SHAP (baseline incl. anchor)"] = bt["rank SHAP (baseline incl. anchor)"].astype(int).astype(str)
    bt["rank permutation"] = bt["rank permutation"].astype(int).astype(str)
    text = "\n".join([
        "# SHAP explanation (PMData)", "",
        f"**Descriptive explanation: {S.DISCLAIMER}** SHAP shows how the fitted model uses its inputs on the rows it was "
        "fitted on; it does not say what would happen if someone's stress changed, and a large value does not mean the "
        "feature affects sleep.", "",
        f"- Models: random forest (lowest MAE of the five learners in E6, though not significantly better than the "
        f"personal baseline there) with `TreeExplainer`, and ridge with `LinearExplainer`. Both fitted on all {p_} PMData "
        f"participants ({n} labelled nights), E6 settings, and explained on the same rows (in-sample, descriptive).",
        "- The models predict the anchored target (SE minus the personal baseline), so SHAP values are in SE points "
        "relative to the baseline. Missing-value indicators the pipeline adds appear as `missing: ...` rows.",
        "- Figures: `results/figures/shap_beeswarm_*.png|pdf` (beeswarm) and `shap_bar_*.png|pdf` (mean |SHAP|); "
        "values in `results/figures/shap_mean_abs.csv`; block comparison in `results/pmdata/SHAP_block_comparison.csv`.", "",
        "## Top features by mean |SHAP|", "",
        "Random forest:", "", _md(top["random_forest"], {"share": "{:.2f}", "rank": "{}"}), "",
        "Ridge:", "", _md(top["ridge"], {"share": "{:.2f}", "rank": "{}"}), "",
        "## Comparison with the existing block permutation importance", "",
        _md(bt), "",
        "Permutation importance is the existing in-sample block importance (`app.pipeline.IMPORTANCE_BLOCKS`, 10 repeats): "
        "MAE increase when a block is shuffled. SHAP columns are the block's mean |summed SHAP|; the 'incl. baseline "
        "anchor' column adds the anchor's deviation from its mean, which is what the permutation importance of the "
        "baseline block implicitly shuffles.", "",
        comparison_paragraph(blk, tables), ""])
    (out_pm / "SHAP_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
