"""Run the paper's experiments and write tables to results/.

    python scripts/run_experiments.py                    # all synthetic experiments (E1-E4)
    python scripts/run_experiments.py --only E1 E3       # a subset
    python scripts/run_experiments.py --source pmdata    # E1 + E4 + E5 on real PMData files
    python scripts/run_experiments.py --only E6 E7      # five-model comparison, weighting study (opt-in, not in the default set)

E1  Main benchmark: baselines vs ridge vs unconstrained vs monotone boosting.
E2  Null control: stress has NO effect; a sound pipeline must report ~0.
E3  Sample-size sweep: how many participants are needed to recover the effect.
E4  Augmentation under misspecification: small "real" set with a threshold
    effect, augmented with linear-SCM synthetic data calibrated per fold.
E5  Within-person permutation test of the stress effect (null vs. real effect).
E6  Five-model comparison (+ ensemble, + baselines) with paired tests over participants.
E7  Does weighting help? Recency-weighted / shrunk baselines and sample weights vs the unweighted default,
    for ridge, hgb_monotone and the best E6 learner (needs E6 results; run E6 first or together).
    Run info for E6/E7 goes to meta_E6_E7.json, so partial runs never overwrite meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import comparison, config  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.data.synthetic import SCMConfig, generate  # noqa: E402
from app.evaluation import (block_permutation_importance, participant_cv, participant_splits,  # noqa: E402
                            stress_permutation_test)  # noqa: E402
from app.features import build_features, labelled  # noqa: E402
from app.modeling import S2SModel  # noqa: E402
from app.pipeline import IMPORTANCE_BLOCKS, make_augmenter  # noqa: E402

SEEDS = [42, 43, 44]
E6_COMMON = {"feature_set": "stress_baseline", "baseline_mode": "expanding", "sample_weighting": "none"}
E6_MODELS = [  # (name, kind): the five learners, the ensemble, the two baselines, and one post-hoc variant
    ("personal_baseline", "personal_baseline"), ("last_night", "last_night"),
    ("ridge", "ridge"), ("mixed_effects", "mixed_effects"), ("mixed_effects_anchored", "mixed_effects_anchored"),
    ("random_forest", "random_forest"), ("hgb_monotone", "hgb_monotone"), ("mlp", "mlp"), ("ensemble", "ensemble"),
]
# Added after the pre-specified analysis had been run on PMData. Reported and tested, but kept OUT of the
# Friedman test, the Holm families, the verdict and the ensemble (which keeps its original five members).
E6_POST_HOC = {"mixed_effects_anchored"}
MIXED_KINDS = {"mixed_effects", "mixed_effects_anchored"}
E6_METRICS = ["mae", "rmse", "r2", "fold_r2_mean", "auroc_poor", "coverage90", "interval_width",
              "monotonicity_violation_rate", "est_gain_minus1", "runtime_sec"]
COVERAGE_FLOOR = 0.88  # flag the ensemble if its 90% coverage falls below this
BOOTSTRAP_SEED = 20240601
KEEP = ["mae", "rmse", "r2", "auroc_poor", "coverage90", "interval_width",
        "monotonicity_violation_rate", "est_gain_minus1", "true_gain_minus1", "effect_abs_error"]

E1_CONFIGS = [
    ("Population mean", {"kind": "population_mean"}),
    ("Personal baseline (past nights)", {"kind": "personal_baseline"}),
    ("Last night's SE", {"kind": "last_night"}),
    ("Ridge, stress + baseline", {"kind": "ridge", "feature_set": "stress_baseline"}),
    ("Boosting, unconstrained", {"kind": "hgb", "feature_set": "stress_baseline"}),
    ("Boosting, monotone, stress only", {"kind": "hgb_monotone", "feature_set": "stress_only"}),
    ("Boosting, monotone, absolute target", {"kind": "hgb_monotone", "feature_set": "stress_baseline",
                                             "anchor_baseline": False}),
    ("Boosting, monotone (main)", {"kind": "hgb_monotone", "feature_set": "stress_baseline"}),
    ("Boosting, monotone, full context", {"kind": "hgb_monotone", "feature_set": "full"}),
]


def feats_of(cfg: SCMConfig) -> pd.DataFrame:
    return labelled(build_features(generate(cfg)))


def summarize(rows: list[dict], by: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metric_cols = [c for c in KEEP if c in df]
    agg = df.groupby(by, sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def e1(feats_by_seed: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for seed, f in feats_by_seed.items():
        for name, kw in E1_CONFIGS:
            m = participant_cv(f, kw)["metrics"]
            rows.append({"model": name, "seed": seed, **{k: m.get(k) for k in KEEP}})
            print(f"  E1 seed={seed} {name:40s} MAE={m['mae']:.3f} R2={m['r2']:.3f} "
                  f"viol={m['monotonicity_violation_rate']:.3f}", flush=True)
    return summarize(rows, ["model"])


def e2() -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        f = feats_of(SCMConfig(effect_scale=0.0, seed=seed))
        pids = np.sort(f["participant_id"].unique())
        rng = np.random.default_rng(seed)
        test_ids = set(rng.choice(pids, size=max(2, len(pids) // 3), replace=False))
        tr, te = f[~f.participant_id.isin(test_ids)], f[f.participant_id.isin(test_ids)]
        for name, kw in [("Ridge", {"kind": "ridge"}), ("Boosting, unconstrained", {"kind": "hgb"}),
                         ("Boosting, monotone", {"kind": "hgb_monotone"})]:
            cv = participant_cv(f, kw, calibrate=False)["metrics"]
            model = S2SModel(**kw).fit(tr, calibrate=False)
            imp = block_permutation_importance(model, te, IMPORTANCE_BLOCKS)
            rows.append({"model": name, "seed": seed, "est_gain_minus1": cv["est_gain_minus1"],
                         "true_gain_minus1": cv.get("true_gain_minus1"),
                         "stress_block_mae_increase": imp["today_stress_features"]["mae_increase"],
                         "baseline_block_mae_increase": imp["personal_se_baseline"]["mae_increase"]})
    df = pd.DataFrame(rows)
    out = df.groupby("model", sort=False).agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.drop(columns=[c for c in out.columns if c.startswith("seed")]).reset_index()


def e3() -> pd.DataFrame:
    rows = []
    for n in [8, 16, 32, 64]:
        for seed in SEEDS:
            f = feats_of(SCMConfig(n_participants=n, seed=seed))
            base = participant_cv(f, {"kind": "personal_baseline"}, max_folds=8, calibrate=False)["metrics"]
            for name, kw in [("Ridge", {"kind": "ridge"}), ("Boosting, monotone", {"kind": "hgb_monotone"})]:
                m = participant_cv(f, kw, max_folds=8, calibrate=False)["metrics"]
                rows.append({"n_participants": n, "model": name, "seed": seed, "r2": m["r2"], "mae": m["mae"],
                             "r2_gain_over_baseline": m["r2"] - base["r2"],
                             "effect_abs_error": m["effect_abs_error"],
                             "est_gain_minus1": m["est_gain_minus1"], "true_gain_minus1": m["true_gain_minus1"]})
            print(f"  E3 n={n} seed={seed} done", flush=True)
    df = pd.DataFrame(rows)
    out = df.groupby(["n_participants", "model"], sort=False).agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.drop(columns=[c for c in out.columns if c.startswith("seed")]).reset_index()


def e4(real_by_seed: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    variants = [("Real only", 0.0, False), ("Real + synthetic (1:1)", 1.0, False),
                ("Real + synthetic (1:3)", 3.0, False), ("Synthetic only, 3x (TSTR)", 3.0, True)]
    for seed, f in real_by_seed.items():
        for vname, ratio, tstr in variants:
            for mname, kw in [("Ridge", {"kind": "ridge"}), ("Boosting, monotone", {"kind": "hgb_monotone"})]:
                aug = make_augmenter(ratio, seed=seed + 100)
                m = participant_cv(f, kw, augment_fn=aug, calibrate=False, train_only_extra=tstr)["metrics"]
                rows.append({"variant": vname, "model": mname, "seed": seed, "mae": m["mae"], "r2": m["r2"],
                             "effect_abs_error": m.get("effect_abs_error"),
                             "est_gain_minus1": m["est_gain_minus1"],
                             "true_gain_minus1": m.get("true_gain_minus1")})
        print(f"  E4 seed={seed} done", flush=True)
    df = pd.DataFrame(rows)
    out = df.groupby(["variant", "model"], sort=False).agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.drop(columns=[c for c in out.columns if c.startswith("seed")]).reset_index()


def e5(data_by_condition: dict[str, dict[int, pd.DataFrame]], n_perm: int = 19) -> pd.DataFrame:
    rows = []
    for cond, by_seed in data_by_condition.items():
        for seed, f in by_seed.items():
            for name, kw in [("Ridge", {"kind": "ridge"}), ("Boosting, monotone", {"kind": "hgb_monotone"})]:
                t = stress_permutation_test(f, kw, n_perm=n_perm, seed=seed)
                rows.append({"condition": cond, "model": name, "seed": seed, **t})
                print(f"  E5 {cond} seed={seed} {name}: obs={t['observed_gain']:.3f} "
                      f"null={t['null_mean_gain']:.3f} p={t['p_value']:.3f}", flush=True)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ensemble_calibration_note(cov: pd.Series, floor: float | None = None) -> str:
    """Limitation note for the ensemble's calibration shortcut; adds a FLAG when 90% coverage is below the floor
    (on average or in any single run)."""
    floor = COVERAGE_FLOOR if floor is None else floor
    flag = ""
    if cov.mean() < floor or (cov < floor).any():
        runs = ", ".join(f"{c:.3f}" for c in cov)
        flag = (f" **FLAG: ensemble 90% coverage is below {floor} (mean {cov.mean():.3f}; per run: {runs}). "
                "Its intervals are probably too narrow, possibly because of this shortcut.**")
    return ("- **Ensemble calibration shortcut.** The ensemble's conformal intervals reuse the inner "
            "out-of-fold member predictions instead of refitting the whole stack for calibration. The NNLS "
            "weights were fitted on those same predictions (5 parameters), so the calibration residuals are "
            "slightly optimistic and the intervals may be a little too narrow. Ensemble 90% coverage: "
            f"{cov.mean():.3f} (target 0.90).{flag}")


def e6(feats_by_seed: dict[int, pd.DataFrame], source: str = "synthetic",
       models: list[tuple[str, str]] | None = None, oof: list | None = None) -> tuple[dict[str, pd.DataFrame], str, dict]:
    """Five-model comparison. Every model is evaluated on the same participant-held-out folds (built once
    per dataset), with conformal calibration on. Statistics use the held-out participant as the unit;
    for synthetic data the participants of all seeds are pooled (each seed is a fresh, independent draw)."""
    models = models or E6_MODELS
    names = [n for n, _ in models]
    pre_names = [n for n in names if n not in E6_POST_HOC]    # the pre-specified comparison set
    post_names = [n for n in names if n in E6_POST_HOC]
    metric_rows, mae_rows, weight_rows, slope_rows = [], [], [], []
    mixed_structures: dict[str, list[str]] = {}
    for seed, f in feats_by_seed.items():
        splits = participant_splits(f)  # leave-one-participant-out, built once and reused by every model
        per_model_mae = {}
        for name, kind in models:
            t0 = time.time()
            cv = participant_cv(f, {"kind": kind, **E6_COMMON}, splits=splits)
            m = {**cv["metrics"], "runtime_sec": time.time() - t0}
            metric_rows.append({"model": name, "seed": seed, **{k: m.get(k) for k in E6_METRICS}})
            per_model_mae[name] = comparison.per_participant_mae(f, cv["pred"])
            if oof is not None:  # optional: keep the out-of-fold prediction of every row (does not change any result)
                oof.append(pd.DataFrame({"seed": seed, "model": name, "participant_id": f["participant_id"].to_numpy(),
                                         "date": f["date"].to_numpy(), "se_next": f["se_next"].to_numpy(),
                                         "oof_pred": cv["pred"]}))
            for fi in cv["fold_info"]:
                held = ",".join(fi["held_out"])
                if kind == "ensemble":
                    weight_rows.append({"seed": seed, "held_out": held, **fi["ensemble_weights"]})
                if kind in MIXED_KINDS:
                    slope_rows.append({"model": name, "post_hoc": name in E6_POST_HOC, "seed": seed,
                                       "held_out": held, "re_structure": fi["mixed_re_structure"],
                                       **fi["mixed_re_summary"]})
                    mixed_structures.setdefault(name, []).append(fi["mixed_re_structure"])
            print(f"  E6 [{source}] seed={seed} {name:18s} MAE={m['mae']:.3f} R2={m['r2']:.3f} "
                  f"cov90={m.get('coverage90') or float('nan'):.3f} {m['runtime_sec']:.0f}s", flush=True)
        wide = pd.DataFrame(per_model_mae)
        wide.insert(0, "seed", seed)
        mae_rows.append(wide.rename_axis("participant_id").reset_index())

    # ---- tables
    raw = pd.DataFrame(metric_rows)
    agg = raw.groupby("model", sort=False)[[c for c in E6_METRICS if c in raw]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    comp = agg.reset_index()
    comp.insert(1, "n_seeds", len(feats_by_seed))
    per_p = pd.concat(mae_rows, ignore_index=True)
    mae = per_p[names].copy()
    mae.index = [f"{s}:{p}" for s, p in zip(per_p["seed"], per_p["participant_id"])]
    mae_pre = mae[pre_names]                                  # post-hoc models never enter these families
    fr = comparison.friedman_test(mae_pre)
    comp["post_hoc"] = comp["model"].isin(E6_POST_HOC)
    comp["mean_participant_mae"] = comp["model"].map(mae.mean())
    comp["mean_rank"] = comp["model"].map(fr["mean_rank"])    # NaN for post-hoc models

    best = comp[~comp["post_hoc"]].loc[lambda d: d["mae_mean"].idxmin(), "model"]  # lowest-MAE pre-specified model
    vs_base = comparison.pairwise_vs(mae_pre, "personal_baseline")
    vs_base = vs_base.merge(comparison.bootstrap_diff_ci(mae_pre, "personal_baseline", seed=BOOTSTRAP_SEED),
                            on="model")
    vs_best = comparison.pairwise_vs(mae_pre, best)
    verdict = comparison.verdict(best, vs_best)
    vs_base.insert(0, "family", "pre-specified: vs personal_baseline")
    vs_best.insert(0, "family", f"pre-specified: vs lowest-MAE model ({best})")
    # Post-hoc models: compared with the personal baseline and with their pre-specified counterpart only;
    # Holm over just those comparisons. These are exploratory and do not affect the verdict.
    post_tests = []
    for pm in post_names:
        refs = [r for r in ("personal_baseline", "mixed_effects") if r in mae.columns]
        ph = pd.DataFrame([{"reference": r, "model": pm, "mean_mae_diff": float((mae[pm] - mae[r]).mean()),
                            "wilcoxon_p": comparison.wilcoxon_p(mae[pm], mae[r])} for r in refs])
        ph["p_holm"] = comparison.holm_adjust(ph["wilcoxon_p"])
        cis = [comparison.bootstrap_diff_ci(mae[[pm, r]], r, seed=BOOTSTRAP_SEED).iloc[0] for r in refs]
        ph["ci_lo"], ph["ci_hi"] = [c["ci_lo"] for c in cis], [c["ci_hi"] for c in cis]
        ph.insert(0, "family", "post-hoc (exploratory)")
        post_tests.append(ph)
    pairwise = pd.concat([vs_base, vs_best] + post_tests, ignore_index=True)

    weights = pd.DataFrame(weight_rows)
    slopes = pd.DataFrame(slope_rows)
    tables = {"E6_model_comparison": comp, "E6_per_participant_mae": per_p, "E6_pairwise_tests": pairwise}
    if len(weights):
        tables["E6_ensemble_weights"] = weights
    if len(slopes):
        tables["E6_mixed_effects_slopes"] = slopes

    # ---- summary text
    cov = raw.loc[raw["model"] == "ensemble", "coverage90"].astype(float) if "ensemble" in names else pd.Series(dtype=float)
    lines = [f"# E6: five-model comparison ({source})", "",
             f"Leave-one-participant-out evaluation on identical folds for every model; {len(mae)} held-out "
             f"participants ({len(feats_by_seed)} dataset run(s), seeds {list(feats_by_seed)}). "
             "Feature set `stress_baseline`, expanding personal baseline, no sample weights.", "",
             "## Verdict", "", verdict["sentence"], ""]
    if not verdict["best_is_clear"]:
        order = " < ".join(m for m in comparison.COMPLEXITY_ORDER if m in pre_names)
        lines += [f"Tied set (not significantly worse than {best}): {', '.join(verdict['tied'])}. "
                  f"Simplicity order used to break ties: {order}.", ""]
    if post_names:
        lines += [f"The verdict, the Friedman test and the Holm families use the {len(pre_names)} pre-specified "
                  f"models only. Post-hoc model(s) ({', '.join(post_names)}) are reported separately below.", ""]
    lines += ["## Results (mean over seeds)", ""]
    show = comp[["model", "mae_mean", "rmse_mean", "r2_mean", "fold_r2_mean_mean", "auroc_poor_mean",
                 "coverage90_mean", "interval_width_mean", "monotonicity_violation_rate_mean",
                 "est_gain_minus1_mean", "runtime_sec_mean", "mean_rank"]].copy()
    show["model"] = [f"{m} (post-hoc)" if m in E6_POST_HOC else m for m in show["model"]]
    show.columns = ["model", "MAE", "RMSE", "R2", "within-person R2", "AUROC SE<85", "cov90", "width",
                    "mono. viol.", "est. gain (-1 stress)", "runtime s", "mean rank"]
    lines += [_md_table(show), "",
              f"Friedman test across the {fr['n_models']} pre-specified models over {fr['n_participants']} "
              f"participants: chi2 = {fr['statistic']:.2f}, p = {fr['p_value']:.4f}. Mean rank 1 = lowest "
              "per-participant MAE (not defined for post-hoc models).", "",
              "## Each model vs the personal baseline", "",
              "Difference = model MAE minus personal-baseline MAE per participant (negative = better than the "
              "baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI "
              "(2,000 resamples of participants).", ""]
    vb = vs_base.drop(columns=["family", "reference"])
    vb.columns = ["model", "MAE diff", "Wilcoxon p", "Holm p", "CI lo", "CI hi"]
    lines += [_md_table(vb, {"Wilcoxon p": "{:.4f}", "Holm p": "{:.4f}"}), "",
              f"## Each model vs the lowest-MAE model ({best})", "",
              "Holm-adjusted across these comparisons. This family decides the verdict above.", ""]
    vbest = vs_best.drop(columns=["family", "reference"])
    vbest.columns = ["model", "MAE diff", "Wilcoxon p", "Holm p"]
    lines += [_md_table(vbest, {"Wilcoxon p": "{:.4f}", "Holm p": "{:.4f}"}), ""]

    if "mixed_effects" in names:
        s_pre = slopes[slopes["model"] == "mixed_effects"] if len(slopes) else slopes
        lines += ["## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)",
                  "",
                  "`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept "
                  "per participant. A held-out person has no random intercept, so their prediction uses the fixed "
                  "effects only. Because the random intercept already explains how high or low each person sleeps "
                  "overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own "
                  "running baseline wobbles around their average (regression to the mean) and not from differences "
                  "between people. On the anchored target (SE minus baseline) that pushes the coefficient toward "
                  "-1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets "
                  "roughly the population-average SE. This is a property of the specification, not a coding error, "
                  "and the model is reported as specified."]
        if len(s_pre) and s_pre["baseline_coef"].notna().any():
            bc = s_pre["baseline_coef"].dropna()
            lines.append(f"Estimated fixed-effect coefficient on the personal baseline across the {len(bc)} folds: "
                         f"mean {bc.mean():.2f} (range {bc.min():.2f} to {bc.max():.2f}); 0 would mean the baseline "
                         "is used fully (as the personal-baseline model does), -1 means it is ignored.")
        lines.append("")
    if post_names:
        lines += ["## Post-hoc variant: mixed_effects_anchored (exploratory)", "",
                  "Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not "
                  "part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the "
                  "structural problem described above, not by its score: it keeps the same anchored target (SE minus "
                  "the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves "
                  "`se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline "
                  "coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own "
                  "baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, "
                  "where it recovers the true average stress effect (and reports about zero on the null control).", ""]
        ph_show = pairwise[pairwise["family"] == "post-hoc (exploratory)"].drop(columns=["family"]).copy()
        ph_show.columns = ["vs", "model", "MAE diff", "Wilcoxon p", "Holm p (2 comparisons)", "CI lo", "CI hi"]
        lines += [_md_table(ph_show, {"Wilcoxon p": "{:.4f}", "Holm p (2 comparisons)": "{:.4f}"}), "",
                  "Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). "
                  "Exploratory: even a significant result here would be a hypothesis for new data.", ""]

    if len(slopes):
        parts = []
        for nm, structs_list in mixed_structures.items():
            sub = slopes[(slopes["model"] == nm) & (slopes["re_structure"] == "slope")]
            structs = ", ".join(f"{k} = {structs_list.count(k)}" for k in sorted(set(structs_list)))
            detail = ""
            if len(sub):
                detail = (f" random-slope SD on stress_dev averaged {sub['slope_sd_per_stress_level'].mean():.3f} SE "
                          f"points per stress level (range {sub['slope_sd_per_stress_level'].min():.3f} to "
                          f"{sub['slope_sd_per_stress_level'].max():.3f}); intercept-slope correlation averaged "
                          f"{sub['intercept_slope_corr'].mean():.2f}.")
            parts.append(f"`{nm}`: structure used in {len(structs_list)} folds ({structs});{detail}")
        lines += ["## Mixed-effects random slopes", "", "  \n".join(parts) +
                  "  \nPer-fold values: `E6_mixed_effects_slopes.csv`.", ""]
    lines += ["## Limitations and notes", ""]
    if len(cov):
        lines.append(ensemble_calibration_note(cov))
    lines += ["- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold "
              "for it; its violation rate is reported in the table.",
              "- The estimated stress gain and what-if curves describe what each model predicts, not a causal "
              "effect of stress on sleep.",
              "- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE "
              "model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.",
              "- 'Better' requires lower mean MAE and Holm-adjusted p < 0.05; otherwise it is called a tie and the "
              "simpler model is preferred (the simplicity order is a judgement call, listed above)."]
    if source == "synthetic":
        lines.append("- Synthetic runs pool the held-out participants of all seeds as independent units.")
    info = {"best_mae_model": best, "verdict": verdict["sentence"], "friedman_p": fr["p_value"],
            "n_participants": int(len(mae)), "models": names, "post_hoc_models": post_names, "bootstrap_seed": BOOTSTRAP_SEED,
            "n_bootstrap": 2000, "ensemble_coverage90": [float(c) for c in cov]}
    return tables, "\n".join(lines) + "\n", info


E7_LEARNERS = ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp", "ensemble"]
E7_ALWAYS = ["ridge", "hgb_monotone"]
E7_H_GRID = [3, 7, 14, 30]
E7_K_GRID = [3, 7, 14]
E7_LAMBDAS = [1, 2]
E7_METRICS = ["mae", "rmse", "r2", "fold_r2_mean", "auroc_poor", "bal_acc_poor"]


def best_learner(comp: pd.DataFrame) -> str:
    """Lowest-MAE *learned* model in an E6 comparison table (baselines cannot be weighted)."""
    learners = comp[comp["model"].isin(E7_LEARNERS)]
    return str(learners.loc[learners["mae_mean"].idxmin(), "model"])


def e7_configs(h_grid=None, k_grid=None, lambdas=None) -> list[dict]:
    """Settings compared against the unweighted default (expanding baseline, no weights).

    Tier "main" = the pre-declared settings (H = config.BASELINE_HALFLIFE_DAYS, k = config.SHRINK_K,
    balanced weights, poor-night lambdas); tier "sensitivity" = the rest of the H / k grids."""
    h_grid = E7_H_GRID if h_grid is None else h_grid
    k_grid = E7_K_GRID if k_grid is None else k_grid
    lambdas = E7_LAMBDAS if lambdas is None else lambdas
    H0, K0 = config.BASELINE_HALFLIFE_DAYS, config.SHRINK_K
    cfgs = [{"config": "default", "tier": "reference", "family": "baseline", "baseline_mode": "expanding",
             "halflife": None, "shrink_k": None, "sample_weighting": "none", "poor_weight": 1.0},
            {"config": f"ewm_H{H0:g}", "tier": "main", "family": "baseline", "baseline_mode": "ewm",
             "halflife": H0, "shrink_k": None, "sample_weighting": "none", "poor_weight": 1.0},
            {"config": f"shrunk_k{K0:g}", "tier": "main", "family": "baseline", "baseline_mode": "shrunk",
             "halflife": None, "shrink_k": K0, "sample_weighting": "none", "poor_weight": 1.0},
            {"config": "balanced", "tier": "main", "family": "weighting", "baseline_mode": "expanding",
             "halflife": None, "shrink_k": None, "sample_weighting": "balanced", "poor_weight": 1.0}]
    cfgs += [{"config": f"poor_nights_lambda{lam:g}", "tier": "main", "family": "weighting",
              "baseline_mode": "expanding", "halflife": None, "shrink_k": None,
              "sample_weighting": "poor_nights", "poor_weight": float(lam)} for lam in lambdas]
    cfgs += [{"config": f"ewm_H{h:g}", "tier": "sensitivity", "family": "baseline", "baseline_mode": "ewm",
              "halflife": h, "shrink_k": None, "sample_weighting": "none", "poor_weight": 1.0}
             for h in h_grid if h != H0]
    cfgs += [{"config": f"shrunk_k{k:g}", "tier": "sensitivity", "family": "baseline", "baseline_mode": "shrunk",
              "halflife": None, "shrink_k": k, "sample_weighting": "none", "poor_weight": 1.0}
             for k in k_grid if k != K0]
    return cfgs


def e7(daily_by_seed: dict[int, pd.DataFrame], best_model: str, source: str = "synthetic",
       models: list[str] | None = None, h_grid=None, k_grid=None, lambdas=None
       ) -> tuple[dict[str, pd.DataFrame], str, dict]:
    """Does weighting help? For each model, every setting is compared with that model's own unweighted
    default (expanding baseline, no sample weights) on identical participant-held-out folds.

    Statistics are as in E6 (paired Wilcoxon on per-participant MAE, Holm-adjusted, bootstrap CI of the MAE
    difference), with Holm applied within each tier (main / sensitivity) for each model. No setting is
    ever selected as a "winner": the main result is the pre-declared settings, the grids are sensitivity."""
    models = models or list(dict.fromkeys(E7_ALWAYS + [best_model]))
    cfgs = e7_configs(h_grid, k_grid, lambdas)
    halflives = sorted({c["halflife"] for c in cfgs if c["halflife"] is not None} | {config.BASELINE_HALFLIFE_DAYS})
    metric_rows, mae_units = [], {m: {} for m in models}
    skipped: list[str] = []
    for seed, daily in daily_by_seed.items():
        frames = {h: labelled(build_features(daily, baseline_halflife=h)) for h in halflives}
        ref = frames[config.BASELINE_HALFLIFE_DAYS]
        for h, fr in frames.items():  # identical rows: the half-life only changes se_baseline_ewm
            assert fr[["participant_id", "date"]].equals(ref[["participant_id", "date"]])
        splits = participant_splits(ref)  # leave-one-participant-out, built once and reused by every setting
        for model in models:
            for c in cfgs:
                if model in MIXED_KINDS and c["sample_weighting"] != "none":
                    if c["config"] not in skipped:
                        skipped.append(c["config"])
                    continue  # sample weights are not applied to the mixed model
                f = frames[c["halflife"]] if c["halflife"] is not None else ref
                kw = {"kind": model, "feature_set": "stress_baseline", "baseline_mode": c["baseline_mode"],
                      "sample_weighting": c["sample_weighting"], "poor_weight": c["poor_weight"],
                      "shrink_k": c["shrink_k"]}
                t0 = time.time()
                cv = participant_cv(f, kw, splits=splits, calibrate=False)
                m = cv["metrics"]
                metric_rows.append({"model": model, "config": c["config"], "seed": seed,
                                    **{k: m.get(k) for k in E7_METRICS}, "runtime_sec": time.time() - t0})
                for pid, v in comparison.per_participant_mae(f, cv["pred"]).items():
                    mae_units[model].setdefault(c["config"], {})[f"{seed}:{pid}"] = v
                print(f"  E7 [{source}] seed={seed} {model:13s} {c['config']:22s} MAE={m['mae']:.3f} "
                      f"AUROC={m.get('auroc_poor') or float('nan'):.3f} {time.time() - t0:.0f}s", flush=True)

    raw = pd.DataFrame(metric_rows)
    meta_cols = pd.DataFrame(cfgs)[["config", "tier", "family", "baseline_mode", "halflife", "shrink_k",
                                    "sample_weighting", "poor_weight"]]
    rows = []
    for model in models:
        mae = pd.DataFrame(mae_units[model])           # units x configs that were run
        present = [c for c in cfgs if c["config"] in mae.columns]
        agg = raw[raw["model"] == model].groupby("config", sort=False)[E7_METRICS].mean()
        agg_sd = raw[raw["model"] == model].groupby("config", sort=False)["mae"].std()
        ci = comparison.bootstrap_diff_ci(mae, "default", seed=BOOTSTRAP_SEED).set_index("model")
        stats_rows = {}
        for tier in ("main", "sensitivity"):
            cols = [c["config"] for c in present if c["tier"] == tier]
            if not cols:
                continue
            t = comparison.pairwise_vs(mae[["default"] + cols], "default").set_index("model")
            stats_rows.update(t.to_dict("index"))
        for c in present:
            name = c["config"]
            r = {"model": model, "config": name, "n_units": int(len(mae)), "mae_std_over_seeds": agg_sd.get(name),
                 **agg.loc[name].to_dict(), "mean_participant_mae": float(mae[name].mean())}
            if name != "default":
                r.update({"mae_diff_vs_default": stats_rows[name]["mean_mae_diff"],
                          "wilcoxon_p": stats_rows[name]["wilcoxon_p"], "p_holm": stats_rows[name]["p_holm"],
                          "ci_lo": ci.loc[name, "ci_lo"], "ci_hi": ci.loc[name, "ci_hi"],
                          "auroc_diff_vs_default": agg.loc[name, "auroc_poor"] - agg.loc["default", "auroc_poor"]})
            rows.append(r)
    table = pd.DataFrame(rows).merge(meta_cols, on="config", how="left")
    lead = ["model", "config", "tier", "family", "baseline_mode", "halflife", "shrink_k", "sample_weighting",
            "poor_weight"]
    table = table[lead + [c for c in table.columns if c not in lead]]

    def verdict_for(r) -> str:
        if r["config"] == "default":
            return "reference"
        if r["p_holm"] < comparison.ALPHA:
            return "helped" if r["mae_diff_vs_default"] < 0 else "hurt"
        return "no significant change"

    table["mae_verdict"] = table.apply(verdict_for, axis=1)

    # ---- summary text
    n_units = int(table["n_units"].max())
    lines = [f"# E7: does weighting help? ({source})", "",
             f"Models: {', '.join(models)} (ridge and hgb_monotone, plus the best learner from E6: {best_model}). "
             f"Each setting is compared with the same model's unweighted default (expanding personal baseline, no "
             f"sample weights) on identical participant-held-out folds; {n_units} held-out participants "
             f"({len(daily_by_seed)} dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.",
             "",
             "How to read this. **Main** = the pre-declared settings "
             f"(half-life H = {config.BASELINE_HALFLIFE_DAYS:g} days, shrinkage k = {config.SHRINK_K:g}, balanced "
             f"weights, poor-night lambda in {sorted({c['poor_weight'] for c in cfgs if c['family'] == 'weighting' and c['sample_weighting'] == 'poor_nights'})}). "
             "**Sensitivity** = the other H / k values; they show how fragile the result is and are *not* "
             "pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = "
             "better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over "
             "participants).", ""]
    fmt = {"Wilcoxon p": "{:.4f}", "Holm p": "{:.4f}"}

    def table_md(sub: pd.DataFrame) -> str:
        s = sub[["config", "mae", "mae_diff_vs_default", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm", "auroc_poor",
                 "auroc_diff_vs_default", "r2", "mae_verdict"]].copy()
        s.columns = ["setting", "MAE", "MAE diff", "CI lo", "CI hi", "Wilcoxon p", "Holm p", "AUROC SE<85",
                     "AUROC diff", "R2", "result"]
        return _md_table(s, fmt)

    for tier, title in (("main", "Main result (pre-declared settings)"), ("sensitivity", "Sensitivity grid")):
        lines += [f"## {title}", ""]
        for model in models:
            sub = table[(table["model"] == model) & (table["tier"].isin(["reference", tier]))]
            lines += [f"### {model}", "", table_md(sub), ""]
    helped = table[(table["tier"] == "main") & (table["mae_verdict"] == "helped")]
    hurt = table[(table["tier"] == "main") & (table["mae_verdict"] == "hurt")]
    lines += ["## In plain words", ""]
    lines.append("- Settings that significantly lowered MAE (main tier): " + (
        "; ".join(f"{r.model} / {r.config} ({r.mae_diff_vs_default:+.3f}, Holm p = {r.p_holm:.4f})"
                  for r in helped.itertuples()) or "none") + ".")
    lines.append("- Settings that significantly raised MAE (main tier): " + (
        "; ".join(f"{r.model} / {r.config} ({r.mae_diff_vs_default:+.3f}, Holm p = {r.p_holm:.4f})"
                  for r in hurt.itertuples()) or "none") + ".")
    lines.append("- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the "
                 "tables. AUROC has no significance test here, so treat AUROC differences as descriptive.")
    lines += ["", "## Limitations and notes", "",
              "- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than "
              "the main setting, that is a hypothesis for new data, not a finding.",
              "- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; "
              "coverage is therefore not reported.",
              "- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night "
              "weights) are not tested.",
              "- What-if curves and importances describe the model, not a causal effect of stress on sleep."]
    if skipped:
        lines.append("- Sample weights are not applied to `mixed_effects`; skipped settings: " + ", ".join(skipped) + ".")
    if source == "synthetic":
        lines.append("- Synthetic runs pool the held-out participants of all seeds as independent units.")
    info = {"models": models, "best_e6_learner": best_model, "configs": [c["config"] for c in cfgs],
            "halflife_main": config.BASELINE_HALFLIFE_DAYS, "shrink_k_main": config.SHRINK_K,
            "bootstrap_seed": BOOTSTRAP_SEED, "n_bootstrap": 2000, "n_units": n_units, "calibrate": False,
            "main_helped": [f"{r.model}/{r.config}" for r in helped.itertuples()],
            "main_hurt": [f"{r.model}/{r.config}" for r in hurt.itertuples()]}
    return {"E7_weights": table}, "\n".join(lines) + "\n", info


def _best_learner_for(source_dir: Path, tables: dict) -> str | None:
    """Best E6 learner: from this run's E6 table if E6 just ran, else from the saved CSV (None if absent)."""
    if "E6_model_comparison" in tables:
        return best_learner(tables["E6_model_comparison"])
    path = source_dir / "E6_model_comparison.csv"
    return best_learner(pd.read_csv(path)) if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "pmdata"], default="synthetic")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    default_todo = ["E1", "E4", "E5"] if args.source == "pmdata" else ["E1", "E2", "E3", "E4", "E5"]
    todo = set(args.only or default_todo)
    out_dir = config.RESULTS_DIR / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"source": args.source, "seeds": SEEDS, "scm_defaults": SCMConfig().to_dict(),
            "se_threshold": config.SE_GOOD_THRESHOLD}
    t0 = time.time()
    tables: dict[str, pd.DataFrame] = {}
    texts: dict[str, str] = {}
    meta_e6e7: dict = {}
    if "E7" in todo and "E6" not in todo and _best_learner_for(out_dir, {}) is None:
        raise SystemExit(f"E7 needs the best learner from E6: run E6 first (missing {out_dir / 'E6_model_comparison.csv'})")

    written: set[str] = set()

    def flush() -> None:
        """Write every finished table / text now, so a crash in a later experiment loses nothing."""
        for name, df in tables.items():
            if name not in written:
                df.round(4).to_csv(out_dir / f"{name}.csv", index=False)
                print(f"\n== {name} ==\n{df.round(3).to_string(index=False)}", flush=True)
                written.add(name)
        for fname, text in texts.items():
            if fname not in written:
                (out_dir / fname).write_text(text, encoding="utf-8")
                print(f"\n== {fname} ==\n{text}", flush=True)
                written.add(fname)
        if meta_e6e7:
            path = out_dir / "meta_E6_E7.json"
            prev = json.loads(path.read_text()) if path.exists() else {}
            prev.update(meta_e6e7)  # a later E7 run adds its own key without losing E6's
            path.write_text(json.dumps(prev, indent=2, default=str))

    def run_e7(daily_by_seed: dict[int, pd.DataFrame]) -> None:
        best = _best_learner_for(out_dir, tables)
        t7 = time.time()
        t, texts["E7_summary.md"], info = e7(daily_by_seed, best, source=args.source)
        tables.update(t)
        meta_e6e7["E7"] = {**info, "runtime_sec": round(time.time() - t7, 1)}

    if args.source == "pmdata":
        daily_real = pmdata_loader.load_pmdata()
        real = labelled(build_features(daily_real))
        meta["data"] = pmdata_loader.describe(real)
        print("PMData:", meta["data"])
        if "E1" in todo:
            tables["E1_benchmark"] = e1({0: real})
            flush()
        if "E4" in todo:
            tables["E4_augmentation"] = e4({0: real})
            flush()
        if "E5" in todo:
            tables["E5_permutation_test"] = e5({"PMData": {0: real}})
            flush()
        if "E6" in todo:
            t6 = time.time()
            t, texts["E6_summary.md"], info = e6({0: real}, source="pmdata")
            tables.update(t)
            meta_e6e7["E6"] = {**info, "runtime_sec": round(time.time() - t6, 1), "data": meta["data"]}
            flush()
        if "E7" in todo:
            run_e7({0: daily_real})
            flush()
    else:
        if "E1" in todo:
            tables["E1_benchmark"] = e1({s: feats_of(SCMConfig(seed=s)) for s in SEEDS})
            flush()
        if "E2" in todo:
            tables["E2_null_control"] = e2()
            flush()
        if "E3" in todo:
            tables["E3_sample_size"] = e3()
            flush()
        if "E4" in todo:
            small = {s: feats_of(SCMConfig(n_participants=8, n_days=120, effect_shape="threshold",
                                           beta_within=0.25, seed=s)) for s in SEEDS}
            tables["E4_augmentation"] = e4(small)
            flush()
        if "E5" in todo:
            tables["E5_permutation_test"] = e5({
                "No effect (null)": {s: feats_of(SCMConfig(effect_scale=0.0, seed=s)) for s in SEEDS},
                "Real effect": {s: feats_of(SCMConfig(seed=s)) for s in SEEDS},
            })
            flush()
        if "E6" in todo:
            t6 = time.time()
            t, texts["E6_summary.md"], info = e6({s: feats_of(SCMConfig(seed=s)) for s in SEEDS}, source="synthetic")
            tables.update(t)
            meta_e6e7["E6"] = {**info, "runtime_sec": round(time.time() - t6, 1), "seeds": SEEDS}
            flush()
        if "E7" in todo:
            run_e7({s: generate(SCMConfig(seed=s)) for s in SEEDS})
            flush()

    flush()
    total = round(time.time() - t0, 1)
    if todo & {"E1", "E2", "E3", "E4", "E5"}:  # meta.json belongs to E1-E5; E6/E7 never touch it
        meta["runtime_sec"] = total
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nWrote {len(tables) + len(texts)} files to {out_dir} in {total} s")


if __name__ == "__main__":
    main()
