"""POST-HOC (not pre-specified) refit cluster bootstrap for the E12 and E14 TOST intervals, plus the permutation-null cross-check for E12.

    python scripts/run_refit_bootstrap.py                 # E12 then E14: 500 resamples each, seed 20240601
    python scripts/run_refit_bootstrap.py --only E14

Writes only new files under results/posthoc_refit_bootstrap/. The pre-specified E12 / E14 results are not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, lifesnaps as L, refit_bootstrap as RB  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.evaluation import stress_permutation_test  # noqa: E402
from app.features import build_features, labelled  # noqa: E402

LABEL = "POST-HOC robustness check (not pre-specified)"
OUT = config.RESULTS_DIR / "posthoc_refit_bootstrap"


def run_e12(n_jobs: int, n_boot: int) -> dict:
    t0 = time.time()
    real = labelled(build_features(pmdata_loader.load_pmdata()))
    units = RB.split_units(real)
    est = RB.pooled_effect_original(units, RB.fit_effect_e12)
    saved = pd.read_csv(config.RESULTS_DIR / "pmdata" / "E12_tost.csv").iloc[0]
    boot = RB.refit_bootstrap(units, RB.fit_effect_e12, n_boot, RB.SEED, n_jobs)
    s = RB.summarise(boot, est, bound=0.5)
    pd.DataFrame({"resample": np.arange(n_boot), "effect": boot}).to_csv(OUT / "E12_refit_bootstrap.csv", index=False)
    perm = stress_permutation_test(real, {"kind": "ridge"}, n_perm=199, seed=0)
    s.update({"analysis": "E12", "n_participants": len(units), "n_nights": int(len(real)), "fixed_model_estimate": float(saved["estimate"]),
              "fixed_model_ci90_lo": float(saved["ci90_lo"]), "fixed_model_ci90_hi": float(saved["ci90_hi"]),
              "perm_null_sd": float(perm["null_sd_gain"]), "perm_null_mean": float(perm["null_mean_gain"]), "perm_observed": float(perm["observed_gain"]),
              "perm_p": float(perm["p_value"]), "perm_n": int(perm["n_perm"]), "runtime_sec": round(time.time() - t0, 1)})
    s["perm_ci_lo"], s["perm_ci_hi"] = s["estimate"] - 1.645 * s["perm_null_sd"], s["estimate"] + 1.645 * s["perm_null_sd"]
    s["perm_inside_bounds"] = bool(s["perm_ci_lo"] > -s["bound"] and s["perm_ci_hi"] < s["bound"])
    return s


def run_e14(n_jobs: int, n_boot: int) -> dict:
    t0 = time.time()
    d, h = L.load_raw(config.LIFESNAPS_DIR)
    feats = L.features_from_panel(L.build_panel(d, h))
    frame = L.analysis_frame(feats, 20)
    units = RB.split_units(frame)
    est = RB.pooled_effect_original(units, RB.fit_effect_e14)
    saved = pd.read_csv(config.RESULTS_DIR / "lifesnaps" / "E14_tost.csv").iloc[0]
    bound = float(saved["bound"])
    boot = RB.refit_bootstrap(units, RB.fit_effect_e14, n_boot, RB.SEED, n_jobs)
    s = RB.summarise(boot, est, bound=bound)
    pd.DataFrame({"resample": np.arange(n_boot), "effect": boot}).to_csv(OUT / "E14_refit_bootstrap.csv", index=False)
    perm = pd.read_csv(config.RESULTS_DIR / "lifesnaps" / "E14_permutation.csv").iloc[0]
    s.update({"analysis": "E14", "n_participants": len(units), "n_nights": int(len(frame)), "fixed_model_estimate": float(saved["estimate"]),
              "fixed_model_ci90_lo": float(saved["ci90_lo"]), "fixed_model_ci90_hi": float(saved["ci90_hi"]),
              "perm_null_sd": float(perm["null_sd"]), "perm_null_mean": float(perm["null_mean"]), "perm_observed": float(perm["observed"]),
              "perm_p": float(perm["p_one_sided"]), "perm_n": int(perm["n_perm"]), "runtime_sec": round(time.time() - t0, 1)})
    s["perm_ci_lo"], s["perm_ci_hi"] = s["estimate"] - 1.645 * s["perm_null_sd"], s["estimate"] + 1.645 * s["perm_null_sd"]
    s["perm_inside_bounds"] = bool(s["perm_ci_lo"] > -s["bound"] and s["perm_ci_hi"] < s["bound"])
    return s


def summary_text(rows: list[dict]) -> str:
    lines = [f"# {LABEL}: refit cluster bootstrap for the E12 and E14 TOST intervals", "",
             "**Post-hoc, not pre-specified.** The pre-specified intervals keep the out-of-fold models fixed and resample participants only, which understates the "
             "uncertainty. Here every resample draws participants with replacement (n draws), re-runs leave-one-participant-out on the resample and recomputes the effect; "
             "all copies of a participant drawn more than once are held out together in the same fold, so no person is in both training and test. 500 resamples, seed 20240601, "
             "90% percentile CI.", ""]
    for s in rows:
        lines += [f"## {s['analysis']}: " + ("PMData ridge stress effect (SE points per stress level), bound +-0.50" if s["analysis"] == "E12"
                                             else "LifeSnaps ridge tension effect (SE points, share 0 vs 1), bound +-0.80"), "",
                  f"- {s['n_participants']} participants, {s['n_nights']} nights. Point estimate {s['estimate']:+.3f} (the pre-specified fixed-model estimate is {s['fixed_model_estimate']:+.3f}).",
                  f"- Pre-specified fixed-model 90% CI: {s['fixed_model_ci90_lo']:+.3f} to {s['fixed_model_ci90_hi']:+.3f} (width {s['fixed_model_ci90_hi'] - s['fixed_model_ci90_lo']:.3f}).",
                  f"- **Refit bootstrap 90% CI: {s['ci90_lo']:+.3f} to {s['ci90_hi']:+.3f}** (width {s['ci90_hi'] - s['ci90_lo']:.3f}; bootstrap mean {s['boot_mean']:+.3f}, SD {s['boot_sd']:.3f}). "
                  + (f"**It lies inside +-{s['bound']:.2f}.**" if s["inside_bounds"] else f"**It does NOT lie inside +-{s['bound']:.2f}.**")
                  + f" One-sided bootstrap p-values {s['p_lower']:.4f} (lower) and {s['p_upper']:.4f} (upper), TOST p = {s['p_tost']:.4f}.",
                  f"- Permutation-null cross-check ({s['perm_n']} permutations{' for E12, run here' if s['analysis'] == 'E12' else ', from E14'}): null SD {s['perm_null_sd']:.3f}; "
                  f"estimate +-1.645 SD = {s['perm_ci_lo']:+.2f} to {s['perm_ci_hi']:+.2f}, "
                  + ("inside" if s["perm_inside_bounds"] else "NOT inside") + f" +-{s['bound']:.2f}.", ""]
    lines += ["Limitations: with 16 (E12) and 31 (E14) participants the bootstrap is approximate; each resample contains roughly 63% of the distinct participants, so the refit models "
              "are trained on fewer people than the original; the effect describes the model, not a causal effect."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["E12", "E14"])
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=RB.N_BOOT)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fn in [("E12", run_e12), ("E14", run_e14)]:
        if name in [x.upper() for x in args.only]:
            rows.append(fn(args.n_jobs, args.n_boot))
            print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).round(5).to_csv(OUT / "refit_summary.csv", index=False)
    text = summary_text(rows)
    (OUT / "POSTHOC_REFIT_SUMMARY.md").write_text(text, encoding="utf-8")
    (OUT / "meta.json").write_text(json.dumps({"label": LABEL, "n_boot": args.n_boot, "seed": RB.SEED}, indent=2))
    print(text)


if __name__ == "__main__":
    main()
