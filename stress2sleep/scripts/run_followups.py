"""Exploratory follow-up analyses on PMData (not part of the pre-specified plan).

    python scripts/run_followups.py --only E10          # calibrated power analysis
    python scripts/run_followups.py --only E9           # both directions (+ report-time check)
    python scripts/run_followups.py --only E8           # person-specific stress sensitivity
    python scripts/run_followups.py                     # E10 then E9

Writes results/pmdata/E9_*.csv, E9_summary.md, E10_*.csv, E10_summary.md and meta_followups.json.
Never touches meta.json or meta_E6_E7.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, followups, followups_report, person_sensitivity  # noqa: E402
from app.data import pmdata_loader  # noqa: E402


def _meta_update(out_dir: Path, key: str, info: dict) -> None:
    path = out_dir / "meta_followups.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    prev[key] = info
    path.write_text(json.dumps(prev, indent=2, default=str))


def run_e10(out_dir: Path, daily: pd.DataFrame, n_sims: int, n_perm: int, n_jobs: int) -> None:
    t0 = time.time()
    res = followups.run_power_analysis(daily, n_sims=n_sims, n_perm=n_perm, n_jobs=n_jobs)
    res["power"].round(4).to_csv(out_dir / "E10_power.csv", index=False)
    res["sims"].round(4).to_csv(out_dir / "E10_simulations.csv", index=False)
    obs_gain = obs_p = None
    e5 = out_dir / "E5_permutation_test.csv"
    if e5.exists():
        r = pd.read_csv(e5)
        r = r[r["model"] == "Ridge"]
        if len(r):
            obs_gain, obs_p = float(r["observed_gain"].iloc[0]), float(r["p_value"].iloc[0])
    text = followups_report.e10_summary(res, obs_gain, obs_p)
    (out_dir / "E10_summary.md").write_text(text, encoding="utf-8")
    _meta_update(out_dir, "E10", {"label": followups.EXPLORATORY_LABEL, "n_sims": n_sims, "n_perm": n_perm,
                                  "calibrated_cfg": res["base_cfg"].to_dict(),
                                  "runtime_sec": round(time.time() - t0, 1)})
    print(text, flush=True)


def run_e9(out_dir: Path, daily: pd.DataFrame) -> None:
    t0 = time.time()
    timing = followups.report_time_check()
    timing["hist"].round(5).to_csv(out_dir / "E9_hours.csv", index=False)
    timing["by_participant"].round(3).to_csv(out_dir / "E9_hours_by_participant.csv", index=False)
    print(f"report hours: {100 * timing['share_05_to_12']:.0f}% between 05 and 12; after-wake share "
          f"{timing['after_wake_share']:.3f}", flush=True)
    res = followups.run_both_directions(daily, timing_days=timing["days"])
    res["models"].round(4).to_csv(out_dir / "E9_model_comparison.csv", index=False)
    res["tests"].round(5).to_csv(out_dir / "E9_tests.csv", index=False)
    res["slopes"].round(4).to_csv(out_dir / "E9_within_person.csv", index=False)
    res["per_participant"].round(4).to_csv(out_dir / "E9_per_participant_mae.csv", index=False)
    text = followups_report.e9_summary(timing, res)
    (out_dir / "E9_summary.md").write_text(text, encoding="utf-8")
    _meta_update(out_dir, "E9", {"label": followups.EXPLORATORY_LABEL, "runtime_sec": round(time.time() - t0, 1),
                                 "timezone": timing["timezone"]})
    print(text, flush=True)


def run_e8(out_dir: Path, daily: pd.DataFrame, n_perm: int = 10000) -> None:
    t0 = time.time()
    res = person_sensitivity.run_person_sensitivity(daily, n_perm=n_perm)
    res["table"].round(5).to_csv(out_dir / "E8_per_participant.csv", index=False)
    e6 = out_dir / "E6_mixed_effects_slopes.csv"
    text = person_sensitivity.e8_summary(res, pd.read_csv(e6) if e6.exists() else None)
    (out_dir / "E8_summary.md").write_text(text, encoding="utf-8")
    mm = res["mixed"]
    _meta_update(out_dir, "E8", {"label": followups.EXPLORATORY_LABEL, "n_perm": n_perm,
                                 "runtime_sec": round(time.time() - t0, 1), "mixed_structure": mm["structure"],
                                 "low_variation_sd": person_sensitivity.LOW_VARIATION_SD})
    print(text, flush=True)


def rebuild_e10_summary(out_dir: Path) -> None:
    """Re-render E10_summary.md from the saved CSV and meta (no simulations are rerun)."""
    from app.data.synthetic import SCMConfig
    meta = json.loads((out_dir / "meta_followups.json").read_text())["E10"]
    res = {"base_cfg": SCMConfig(**meta["calibrated_cfg"]), "power": pd.read_csv(out_dir / "E10_power.csv"),
           "n_perm": int(meta["n_perm"]), "alpha": 0.05}
    e5 = pd.read_csv(out_dir / "E5_permutation_test.csv")
    e5 = e5[e5["model"] == "Ridge"]
    text = followups_report.e10_summary(res, float(e5["observed_gain"].iloc[0]), float(e5["p_value"].iloc[0]))
    (out_dir / "E10_summary.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true", help="re-render E10_summary.md from saved results")
    ap.add_argument("--only", nargs="*", default=["E10", "E9"])
    ap.add_argument("--n-sims", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=19)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    out_dir = config.RESULTS_DIR / "pmdata"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        rebuild_e10_summary(out_dir)
        return
    daily = pmdata_loader.load_pmdata()
    todo = [e.upper() for e in args.only]
    if "E8" in todo:
        run_e8(out_dir, daily)
    if "E10" in todo:
        run_e10(out_dir, daily, args.n_sims, args.n_perm, args.n_jobs)
    if "E9" in todo:
        run_e9(out_dir, daily)


if __name__ == "__main__":
    main()
