"""E14 LifeSnaps replication (rules in NEXT_STEPS.md, section "E14 (approved)").

    python scripts/run_lifesnaps.py --stage power     # step 0: calibrated power simulation -> TOST bound (no model on real data)
    # ... write the bound into NEXT_STEPS.md ("E14 TOST bound (SE points, tension share 0 vs 1): X") ...
    python scripts/run_lifesnaps.py --stage models    # refuses to run unless NEXT_STEPS.md holds the bound found in step 0

Only the copies in data/raw/lifesnaps/ are read. Writes new files under results/lifesnaps/ only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, lifesnaps as L, lifesnaps_power as P, lifesnaps_report as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BOUND_RE = re.compile(r"E14 TOST bound \(SE points, tension share 0 vs 1\): (\d+(?:\.\d+)?)\*\*")


def read_bound_from_next_steps(path: Path | None = None) -> float | None:
    text = (path or ROOT / "NEXT_STEPS.md").read_text(encoding="utf-8")
    m = BOUND_RE.search(text)
    return float(m.group(1)) if m else None


def load_data(root: Path):
    d, h = L.load_raw(root)
    panel = L.build_panel(d, h)
    return d, h, panel, L.features_from_panel(panel)


def stage_power(out: Path, root: Path, n_jobs: int) -> None:
    t0 = time.time()
    d, h, panel, feats = load_data(root)
    analysis = L.analysis_frame(feats, 20)
    cal = P.calibrate(panel, analysis)
    res = P.run_power(cal, n_jobs=n_jobs)
    res["sims"].round(5).to_csv(out / "E14_power_simulations.csv", index=False)
    res["power"].round(4).to_csv(out / "E14_power.csv", index=False)
    b = res["bound"]
    (out / "E14_power_bound.json").write_text(json.dumps({"bound": b["bound"], "beta_exact": b["beta_exact"], "rho": res["rho"], "kappa": res["kappa"],
                                                          "n_perm": res["n_perm"], "n_sims": res["n_sims"],
                                                          "runtime_sec": round(time.time() - t0, 1)}, indent=2))
    text = R.power_summary(res, cal)
    (out / "E14_power_summary.md").write_text(text, encoding="utf-8")
    print(text)
    print("BOUND =", b["bound"])


def stage_models(out: Path, root: Path) -> None:
    pj = out / "E14_power_bound.json"
    if not pj.exists():
        raise SystemExit("Run --stage power first: the TOST bound comes from the power simulation.")
    bound_sim = json.loads(pj.read_text())["bound"]
    bound_doc = read_bound_from_next_steps()
    if bound_sim is None or bound_doc is None or abs(bound_sim - bound_doc) > 1e-9:
        raise SystemExit(f"NEXT_STEPS.md must state the TOST bound found by the power simulation ({bound_sim}) before models are run "
                         f"(found: {bound_doc}).")
    t0 = time.time()
    d, h, panel, feats = load_data(root)
    _, dedupe = L.dedupe_hourly(h)
    steps = L.selection_steps(d, panel, feats)
    steps.to_csv(out / "E14_selection_steps.csv", index=False)
    res = L.run_primary(feats, bound_doc, n_perm=L.N_PERM, n_boot=L.N_BOOT, min_nights=20)
    # sensitivity analyses (ridge vs baseline + effect/TOST only)
    variants = [("primary (reference)", feats, 20), ("analysis set >= 10 nights", feats, 10)]
    variants.append(("Fitbit sleep_efficiency as outcome", L.features_from_panel(panel, outcome="fitbit"), 20))
    variants.append(("any tense answer (max) as input", L.features_from_panel(panel, tension="any"), 20))
    variants.append(("same-day answers (AUDIT, after the night)", L.features_from_panel(panel, alignment="same_day"), 20))
    rows = []
    for label, ft, mn in variants:
        v = L.run_variant(ft, label, mn, bound_doc)
        c, t = v["cmp"], v["tost"]
        rows.append({"analysis": label, "participants": c["n_participants"], "nights": c["n_nights"],
                     "diff vs baseline": c["mae_diff_model_minus_baseline"], "95% CI": f"{c['ci_lo']:+.3f} to {c['ci_hi']:+.3f}",
                     "Wilcoxon p": c["wilcoxon_p"], "effect": t["estimate"], "90% CI lo": t["ci90_lo"], "90% CI hi": t["ci90_hi"],
                     "equivalent": bool(t["equivalent"])})
        print("sensitivity done:", label, flush=True)
    sens = pd.DataFrame(rows)
    sens.round(5).to_csv(out / "E14_sensitivity.csv", index=False)
    res["oof"].round(5).to_csv(out / "E14_oof_predictions.csv", index=False)
    pd.DataFrame([{**{k: v for k, v in res["cmp_ridge"].items() if not k.startswith("_")}, "model": "ridge"},
                  {**{k: v for k, v in res["cmp_rf"].items() if not k.startswith("_")}, "model": "random_forest"}]).round(5).to_csv(
        out / "E14_primary.csv", index=False)
    pd.DataFrame([{**res["tost"], "bound": bound_doc}]).round(5).to_csv(out / "E14_tost.csv", index=False)
    pd.DataFrame([{**res["perm"], "holm_p_perm": res["holm"][1], "holm_p_rf": res["holm"][0]}]).round(5).to_csv(out / "E14_permutation.csv", index=False)
    res["cmp_ridge"]["_mae"].round(5).rename_axis("participant_id").reset_index().to_csv(out / "E14_per_participant_mae.csv", index=False)
    text = R.e14_summary(res, steps, dedupe, sens, bound_doc)
    (out / "E14_summary.md").write_text(text, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"label": R.LABEL, "bound": bound_doc, "verdict": res["verdict"], "dedupe": dedupe,
                                               "n_perm": L.N_PERM, "n_boot": L.N_BOOT, "runtime_sec": round(time.time() - t0, 1)}, indent=2, default=str))
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["power", "models"], required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    root = config.LIFESNAPS_DIR
    if not root.exists():
        raise SystemExit(f"LifeSnaps folder not found: {root}")
    out = config.RESULTS_DIR / "lifesnaps"
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "power":
        stage_power(out, root, args.n_jobs)
    else:
        stage_models(out, root)


if __name__ == "__main__":
    main()
