"""Make the paper figures from the SAVED result files in results/ (nothing is re-run).

    python scripts/make_figures.py                      # writes results/figures/*.png (300 dpi) and *.pdf
    python scripts/make_figures.py --results results --out results/figures

Only CSV / JSON files are read. Figure 3 needs results/pmdata/whatif_curves.csv, which
``scripts/export_whatif_curves.py`` writes once (the experiments did not save what-if curves).
Figures have no titles inside the image; captions belong in the paper. Everything shown describes models or
associations in these data, not causal effects of stress on sleep.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DPI = 300
BOOT_SEED = 20240601
N_BOOT = 2000

BLUE, ORANGE, GREY, BLACK, GREEN = "#0072B2", "#D55E00", "#8c8c8c", "#222222", "#009E73"
LABELS = {
    "personal_baseline": "Personal baseline", "last_night": "Last night's SE", "ridge": "Ridge",
    "mixed_effects": "Mixed effects", "mixed_effects_anchored": "Mixed effects, anchored (post-hoc)",
    "random_forest": "Random forest", "hgb_monotone": "Boosting, monotone", "mlp": "MLP", "ensemble": "Ensemble",
}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": DPI,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    })


def _legend_below(ax, offset: float = -0.17, **kw):
    """Legend under the axes so it can never cover data (the saved figure is cropped to include it)."""
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, offset), frameon=False, **kw)


def _read(results: Path, rel: str) -> pd.DataFrame:
    path = results / rel
    if not path.exists():
        raise FileNotFoundError(f"missing saved result file: {path} (run the experiment that writes it first)")
    return pd.read_csv(path)


def _label(m: str) -> str:
    return LABELS.get(m, m)


# ------------------------------------------------------------------------------------------------ figure 1
def bootstrap_mean_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over participants (whole participants resampled)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boot = v[idx].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def fig1_legacy(results: Path):
    """Superseded by fig1: mean of per-participant MAEs (does not match the pooled MAE of the E6 table)."""
    per = _read(results, "pmdata/E6_per_participant_mae.csv")
    comp = _read(results, "pmdata/E6_model_comparison.csv").set_index("model")
    models = [c for c in per.columns if c not in {"participant_id", "seed"}]
    per = per.groupby("participant_id")[models].mean()
    rows = []
    for m in models:
        lo, hi = bootstrap_mean_ci(per[m].to_numpy())
        rows.append({"model": m, "mean": float(per[m].mean()), "lo": lo, "hi": hi,
                     "post_hoc": bool(comp.loc[m, "post_hoc"]) if "post_hoc" in comp else False})
    d = pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)
    base = float(per["personal_baseline"].mean())
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvline(base, color=GREY, ls="--", lw=1.4, zorder=1)
    ax.text(base, -0.9, "Personal baseline", ha="center", va="bottom", color=GREY, fontsize=10.5)
    ax.set_ylim(len(d) - 0.5, -1.2)
    for i, r in d.iterrows():
        col = GREY if r["model"] == "personal_baseline" else (ORANGE if r["post_hoc"] else BLUE)
        ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="o", color=col, ms=7,
                    mfc="white" if r["post_hoc"] else col, capsize=3, lw=1.6, zorder=3)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([_label(m) for m in d["model"]])
    ax.set_xlabel("Mean per-participant absolute error of next-night SE (SE points; 95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def pooled_diff_cluster_bootstrap(oof: pd.DataFrame, reference: str = "personal_baseline", n_boot: int = N_BOOT,
                                  seed: int = BOOT_SEED) -> pd.DataFrame:
    """Pooled MAE of every model minus the reference model's pooled MAE (negative = better than the reference), with a
    95% cluster-bootstrap CI: whole participants are resampled with replacement, the pooled MAE is recomputed on each
    resample for every model, and the same resamples are used for all models. Pooled = mean over all rows, exactly
    the MAE of the E6 table."""
    oof = oof.assign(abs_err=(oof["se_next"] - oof["oof_pred"]).abs())
    s = oof.pivot_table(index="participant_id", columns="model", values="abs_err", aggfunc="sum")
    n = oof[oof["model"] == reference].groupby("participant_id").size().reindex(s.index).to_numpy(float)
    pooled = s.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    denom = n[idx].sum(axis=1)
    rows = []
    for m in s.columns:
        if m == reference:
            continue
        v = s[m].to_numpy(float)
        boot = v[idx].sum(axis=1) / denom - s[reference].to_numpy(float)[idx].sum(axis=1) / denom
        rows.append({"model": m, "pooled_mae": float(pooled[m]), "diff": float(pooled[m] - pooled[reference]),
                     "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))})
    out = pd.DataFrame(rows)
    out.attrs["reference_mae"] = float(pooled[reference])
    return out


def fig1(results: Path):
    oof = _read(results, "pmdata/E6_oof_predictions.csv")
    comp = _read(results, "pmdata/E6_model_comparison.csv").set_index("model")
    d = pooled_diff_cluster_bootstrap(oof).sort_values("diff", ascending=False).reset_index(drop=True)
    d["post_hoc"] = [bool(comp.loc[m, "post_hoc"]) for m in d["model"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axvline(0, color=GREY, ls="--", lw=1.4, zorder=1)
    for i, r in d.iterrows():
        col = ORANGE if r["post_hoc"] else BLUE
        ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", color=col, ms=7,
                    mfc="white" if r["post_hoc"] else col, capsize=3, lw=1.6, zorder=3)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{_label(m)} ({v:.2f})" for m, v in zip(d["model"], d["pooled_mae"])])
    ref = d.attrs.get("reference_mae", float(comp.loc["personal_baseline", "mae_mean"]))
    ax.text(0.012, -0.9, f"Personal baseline ({ref:.2f}) = 0", ha="left", va="bottom", color=GREY, fontsize=10.5)
    ax.set_ylim(len(d) - 0.5, -1.2)
    ax.set_xlabel("Pooled MAE minus personal-baseline pooled MAE (SE points; 95% cluster-bootstrap CI)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 2
def best_learner_vs_baseline(comp: pd.DataFrame) -> str:
    """Lowest-MAE pre-specified model other than the personal baseline (post-hoc models excluded)."""
    c = comp[~comp["post_hoc"].astype(bool) & (comp["model"] != "personal_baseline")]
    return str(c.sort_values("mae_mean").iloc[0]["model"])


def fig2(results: Path):
    per = _read(results, "pmdata/E6_per_participant_mae.csv")
    comp = _read(results, "pmdata/E6_model_comparison.csv")
    best = best_learner_vs_baseline(comp)
    d = per.groupby("participant_id")[["personal_baseline", best]].mean()
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    for _, r in d.iterrows():
        better = r[best] < r["personal_baseline"]
        ax.plot([0, 1], [r["personal_baseline"], r[best]], "-", color=BLUE if better else ORANGE, lw=1.1, alpha=0.7,
                zorder=1)
    ax.scatter(np.zeros(len(d)), d["personal_baseline"], color=BLACK, s=30, zorder=3)
    ax.scatter(np.ones(len(d)), d[best], color=BLACK, s=30, zorder=3)
    ax.plot([0, 1], [d["personal_baseline"].mean(), d[best].mean()], "D-", color=BLACK, mfc="white", ms=9, lw=2,
            zorder=4, label="Mean over participants")
    n_better = int((d[best] < d["personal_baseline"]).sum())
    ax.plot([], [], color=BLUE, label=f"Model lower error ({n_better} of {len(d)})")
    ax.plot([], [], color=ORANGE, label=f"Model higher error ({len(d) - n_better} of {len(d)})")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Personal baseline", _label(best)])
    ax.set_xlim(-0.35, 1.35)
    ax.set_yscale("log")
    ticks = [t for t in (1.5, 2, 3, 5, 10) if d.min().min() * 0.85 <= t <= d.max().max() * 1.15]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylabel("Per-participant mean absolute error (SE points, log scale)")
    ax.grid(axis="x", visible=False)
    _legend_below(ax, offset=-0.1, fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 3
def fig3(results: Path):
    w = _read(results, "pmdata/whatif_curves.csv")
    pid, n = str(w["participant_id"].iloc[0]), int(w["n_days"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for m, col, mk in [("hgb", ORANGE, "s"), ("hgb_monotone", BLUE, "o")]:
        s = w[w["model"] == m].sort_values("stress_level")
        ax.fill_between(s["stress_level"], s["pred_se_q10"], s["pred_se_q90"], color=col, alpha=0.15, lw=0)
        ax.plot(s["stress_level"], s["pred_se_mean"], marker=mk, color=col, lw=2.2, ms=7,
                label=str(s["model_label"].iloc[0]))
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("Today's stress rating (1 = very relaxed, 5 = highly stressed)")
    ax.set_ylabel("Predicted next-night sleep efficiency (SE, %)")
    leg = _legend_below(ax, offset=-0.2, title=f"Participant {pid}: mean and 10-90% range over {n} days",
                        title_fontsize=9.5)
    leg._legend_box.align = "left"
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 4
def fig4(results: Path):
    p = _read(results, "pmdata/E10_power.csv").sort_values("target_gain")
    e5 = _read(results, "pmdata/E5_permutation_test.csv")
    obs = float(e5[e5["model"] == "Ridge"]["observed_gain"].iloc[0])
    n = int(p["n_sims"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.axhline(0.8, color=GREY, ls="--", lw=1.3)
    ax.text(0.75, 0.81, "80% power", ha="center", va="bottom", color=GREY, fontsize=10.5)
    ax.axvline(obs, color=ORANGE, ls=":", lw=2, label=f"PMData ridge estimate ({obs:.2f})")
    ax.errorbar(p["target_gain"], p["power"], yerr=[p["power"] - p["ci_lo"], p["ci_hi"] - p["power"]], fmt="o-",
                color=BLUE, lw=2, ms=7, capsize=3, label="Simulated power (95% Wilson CI)")
    ax.set_xlabel("True stress effect: SE gain from one level less stress (SE points)")
    ax.set_ylabel(f"Power (share of {n} simulated studies with p ≤ 0.05)")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 5
def fig5(results: Path):
    s = _read(results, "pmdata/E9_within_person.csv")
    short = {"A: today's stress -> tonight's SE": "Stress → next-night SE",
             "B: tonight's SE -> tomorrow's stress": "Night's SE → next-day stress"}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))
    specs = [("A", "Within-person slope (SE points per stress level, 95% CI)"),
             ("B", "Within-person slope (stress levels per SE point, 95% CI)")]
    for ax, (key, xl) in zip(axes, specs):
        sub = s[s["direction"].str.startswith(key)].reset_index(drop=True)
        ax.axvline(0, color=GREY, lw=1.3)
        for i, r in sub.iterrows():
            sens = "sensitivity" in r["direction"]
            ax.errorbar(r["beta"], i, xerr=[[r["beta"] - r["ci_lo"]], [r["ci_hi"] - r["beta"]]], fmt="o",
                        color=GREY if sens else BLUE, mfc="white" if sens else BLUE, ms=8, capsize=4, lw=2)
        labels = []
        for _, r in sub.iterrows():
            d = r["direction"]
            if "sensitivity" in d:
                labels.append("Sensitivity: report timing\nrestricted" if key == "A" else "Sensitivity: report after\nwaking only")
            else:
                labels.append(short[d] + f"\n(n = {int(r['n_participants'])} people)")
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(sub) - 0.5, -0.5)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 6
CLIP = 4.0


def fig6(results: Path):
    t = _read(results, "pmdata/E8_per_participant.csv")
    t = t.sort_values(["stress_sd", "participant_id"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    ax.axvline(0, color=GREY, lw=1.3)
    for i, r in t.iterrows():
        col = GREY if bool(r["low_variation"]) else BLACK
        if pd.isna(r["slope"]):
            ax.text(0, i, "no estimate (too few days, constant stress)", ha="center", va="center", color=GREY,
                    fontsize=9.5)
            continue
        lo, hi = r["slope"] - 1.96 * r["se_slope"], r["slope"] + 1.96 * r["se_slope"]
        ax.plot([max(lo, -CLIP), min(hi, CLIP)], [i, i], color=col, lw=2, solid_capstyle="butt")
        if lo < -CLIP:
            ax.plot(-CLIP, i, marker="<", color=col, ms=6)
        if hi > CLIP:
            ax.plot(CLIP, i, marker=">", color=col, ms=6)
        ax.plot(r["slope"], i, "o", color=col, ms=7, zorder=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{r.participant_id} (stress SD {r.stress_sd:.2f})" for r in t.itertuples()])
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xlim(-CLIP - 0.3, CLIP + 0.3)
    ax.set_xlabel("Within-person slope of next-night SE on stress (SE points per stress level, 95% CI)")
    ax.plot([], [], "o-", color=BLACK, label="Adequate stress variation (SD ≥ 0.5)")
    ax.plot([], [], "o-", color=GREY, label="Low stress variation (SD < 0.5)")
    _legend_below(ax, offset=-0.09, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 7
def fig7(results: Path):
    h = _read(results, "pmdata/E9_hours.csv")
    tz = "local time"
    meta = results / "pmdata" / "meta_followups.json"
    if meta.exists():
        tz = json.loads(meta.read_text()).get("E9", {}).get("timezone", tz)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.axvspan(4.5, 11.5, color=GREEN, alpha=0.10, lw=0, label="placeholder")
    ax.bar(h["hour"], h["n_reports"], width=0.8, color=BLUE)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(-0.7, 23.7)
    ax.set_xlabel(f"Hour of day of the stress report ({tz})")
    ax.set_ylabel("Number of stress reports")
    share = float(h.loc[(h["hour"] >= 5) & (h["hour"] <= 11), "n_reports"].sum() / h["n_reports"].sum())
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREEN, alpha=0.10)],
              labels=[f"05:00-12:00 ({100 * share:.0f}% of reports)"], loc="upper right", frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 8
def fig8(results: Path):
    e1 = _read(results, "synthetic/E1_benchmark.csv")
    e6 = _read(results, "synthetic/E6_model_comparison.csv")
    e1 = e1[~e1["model"].isin(["Population mean", "Personal baseline (past nights)", "Last night's SE"])]
    e6 = e6[~e6["model"].isin(["personal_baseline", "last_night"])]
    true, true_sd = float(e1["true_gain_minus1_mean"].iloc[0]), float(e1["true_gain_minus1_std"].iloc[0])
    rows = [("E1", r["model"], r["est_gain_minus1_mean"], r["est_gain_minus1_std"]) for _, r in e1.iterrows()]
    rows += [("E6", _label(r["model"]), r["est_gain_minus1_mean"], np.nan) for _, r in e6.iterrows()]
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.axvspan(true - true_sd, true + true_sd, color=GREEN, alpha=0.15, lw=0)
    ax.axvline(true, color=GREEN, lw=2, label=f"True gain ({true:.2f}; band = SD over 3 seeds)")
    for i, (grp, name, est, sd) in enumerate(rows):
        if grp == "E1":
            ax.errorbar(est, i, xerr=None if pd.isna(sd) else sd, fmt="o", color=BLUE, ms=7, capsize=3, lw=1.6)
        else:
            ax.plot(est, i, "D", color=ORANGE, ms=7)
    ax.plot([], [], "o", color=BLUE, label="Main benchmark (mean ± SD over 3 seeds)")
    ax.plot([], [], "D", color=ORANGE, label="Five-model comparison (48 pooled participants)")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Estimated SE gain from one level less stress (SE points)")
    ax.grid(axis="y", visible=False)
    _legend_below(ax, offset=-0.11, fontsize=10)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------ figure 9
def fig9(results: Path):
    """E11 timing audit: (a) pooled MAE minus the personal baseline's on the same nights for alignments A, B, C (ridge and
    random forest); (b) out-of-fold permutation importance of each wellness item under B."""
    oof = _read(results, "pmdata/E11_oof_predictions.csv")
    imp = _read(results, "pmdata/E11_importance.csv")
    d = pooled_diff_cluster_bootstrap(oof).set_index("model")
    cols = {"A": BLUE, "B": ORANGE, "C": GREEN}
    names = {"A": "A strict (day before)", "B": "B morning-after", "C": "C days e-3..e + previous SE"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.axvline(0, color=GREY, ls="--", lw=1.4, zorder=1)
    y, ticks, tl = 0, [], []
    for kind, lab in [("ridge", "Ridge"), ("random_forest", "Random forest")]:
        for a in "ABC":
            r = d.loc[f"{kind}_{a}"]
            ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", color=cols[a], ms=7,
                        capsize=3, lw=1.6, zorder=3)
            ticks.append(y)
            tl.append(f"{lab}, {a}")
            y += 1
        y += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(tl)
    ax.set_ylim(y - 1.2, -1.0)
    ax.text(0.0, -0.75, f"Personal baseline ({d.attrs['reference_mae']:.2f}) = 0", ha="center", va="bottom", color=GREY, fontsize=10)
    ax.set_xlabel("Pooled MAE minus personal-baseline MAE" + chr(10) + "on the same nights (SE points; 95% CI)")
    ax.grid(axis="y", visible=False)
    for a in "ABC":
        ax.plot([], [], "o", color=cols[a], label=names[a])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, ncol=1, fontsize=10)
    items = ["fatigue", "mood", "readiness", "soreness", "stress"]
    pos = np.arange(len(items))
    for j, (kind, lab, col) in enumerate([("ridge", "Ridge", BLUE), ("random_forest", "Random forest", ORANGE)]):
        sub = imp[imp["model"] == kind].set_index("item").reindex(items)
        bx.barh(pos + (j - 0.5) * 0.36, sub["mae_increase_mean"], height=0.34, xerr=sub["mae_increase_sd"], color=col, label=lab,
                capsize=2, error_kw={"lw": 1.2})
    bx.axvline(0, color=GREY, lw=1.2)
    bx.set_yticks(pos)
    bx.set_yticklabels([i.capitalize() for i in items])
    bx.invert_yaxis()
    bx.set_xlabel("MAE increase when the item is shuffled" + chr(10) + "(morning-after inputs, SE points)")
    bx.grid(axis="y", visible=False)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False, ncol=2, fontsize=10)
    fig.tight_layout(w_pad=3.0)
    fig.text(0.99, -0.02, "B and C use inputs reported after the night: audit models, not forecasts.", ha="right", va="bottom",
             fontsize=9, color="#555555", style="italic")
    return fig


# ------------------------------------------------------------------------------------------------ figure 10
def fig10(results: Path):
    """E13 (MMASH): Daily Stress Inventory score vs actigraphic sleep efficiency, one night per participant (between-person)."""
    from scipy import stats as _st
    t = _read(results, "mmash/E13_participants.csv").dropna(subset=["sleep_efficiency", "dsi"])
    c = _read(results, "mmash/E13_correlations.csv")
    prim = c[c["role"] == "primary"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.scatter(t["dsi"], t["sleep_efficiency"], s=55, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    slope, icpt, lo, hi = _st.theilslopes(t["sleep_efficiency"], t["dsi"])
    xs = np.array([t["dsi"].min(), t["dsi"].max()])
    (line,) = ax.plot(xs, icpt + slope * xs, "--", color=GREY, lw=1.6, zorder=2, label="Theil-Sen line (descriptive)")
    ax.text(0.03, 0.04, f"Spearman rho = {prim['rho']:+.2f} (95% CI {prim['ci_lo']:+.2f} to {prim['ci_hi']:+.2f})" + chr(10)
            + f"n = {int(prim['n'])}; one-sided p (rho < 0) = {prim['p_one_sided_less']:.2f}", transform=ax.transAxes,
            fontsize=10.5, va="bottom", ha="left", bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#cccccc"})
    ax.set_xlabel("Daily Stress Inventory score (higher = more daily stress)")
    ax.set_ylabel("Actigraphic sleep efficiency of the night (%)")
    ax.legend(handles=[line], loc="upper right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.text(0.99, -0.02, "Between-person, exploratory; one night per participant.", ha="right", va="bottom", fontsize=9,
             color="#555555", style="italic")
    return fig


BUILDERS = {"fig1_e6_pmdata_pooled_mae_diff": fig1, "fig1_legacy_per_participant": fig1_legacy, "fig2_best_vs_baseline_paired": fig2, "fig3_whatif_hgb_vs_monotone": fig3,
            "fig4_e10_power_curve": fig4, "fig5_e9_within_person_slopes": fig5, "fig6_e8_person_slopes": fig6,
            "fig7_e9_report_hours": fig7, "fig8_synthetic_est_vs_true_gain": fig8,
            "fig9_e11_timing_audit": fig9, "fig10_e13_mmash_scatter": fig10}


def build_all(results: Path | str | None = None) -> dict:
    """Build every figure (not saved); returns {name: matplotlib Figure}."""
    _style()
    results = Path(results or ROOT / "results")
    return {name: fn(results) for name, fn in BUILDERS.items()}


def main(results: Path | str | None = None, out: Path | str | None = None) -> list[Path]:
    results = Path(results or ROOT / "results")
    out = Path(out or results / "figures")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    _style()
    for name, fn in BUILDERS.items():
        fig = fn(results)
        for ext in ("png", "pdf"):
            path = out / f"{name}.{ext}"
            fig.savefig(path, dpi=DPI, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
        print(f"wrote {name}.png / .pdf", flush=True)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.results, a.out)
