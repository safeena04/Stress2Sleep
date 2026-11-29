"""E11 timing audit and E12 equivalence test on night-filtered PMData (design pre-specified in NEXT_STEPS.md).

    python scripts/run_timing_audit.py                 # E11 then E12, full settings
    python scripts/run_timing_audit.py --only E12

Writes only new files: results/pmdata/E11_*.csv|md, E12_*.csv|md and meta_timing_audit.json.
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

from app import config, timing_audit, timing_report  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.features import build_features, labelled  # noqa: E402


def _meta(out: Path, key: str, info: dict) -> None:
    p = out / "meta_timing_audit.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev[key] = info
    p.write_text(json.dumps(prev, indent=2, default=str))


def run_e11(out: Path, daily: pd.DataFrame) -> None:
    t0 = time.time()
    res = timing_audit.run_timing_audit(daily, n_boot=timing_audit.N_BOOT, n_repeats=10)
    res["table"].round(5).to_csv(out / "E11_alignment_comparison.csv", index=False)
    res["tests"].round(5).to_csv(out / "E11_tests.csv", index=False)
    res["importance"].round(5).to_csv(out / "E11_importance.csv", index=False)
    res["per_participant_mae"].round(5).rename_axis("participant_id").reset_index().to_csv(
        out / "E11_per_participant_mae.csv", index=False)
    res["oof"].round(5).to_csv(out / "E11_oof_predictions.csv", index=False)
    text = timing_report.e11_summary(res)
    (out / "E11_summary.md").write_text(text, encoding="utf-8")
    _meta(out, "E11", {"n_rows": int(len(res["frame"])), "verdict": res["verdict"], "n_boot": timing_audit.N_BOOT,
                       "n_repeats": 10, "runtime_sec": round(time.time() - t0, 1)})
    print(text, flush=True)


def run_e12(out: Path, daily: pd.DataFrame) -> None:
    t0 = time.time()
    real = labelled(build_features(daily))
    r = timing_audit.run_equivalence(real, bound=0.5, n_boot=timing_audit.N_BOOT)
    e5 = out / "E5_permutation_test.csv"
    e5_obs = None
    if e5.exists():
        d = pd.read_csv(e5)
        e5_obs = float(d[d["model"] == "Ridge"]["observed_gain"].iloc[0])
        print(f"E12 estimate {r['estimate']:.4f} vs E5 observed_gain {e5_obs:.4f}", flush=True)
    pd.DataFrame([r]).round(5).to_csv(out / "E12_tost.csv", index=False)
    text = timing_report.e12_summary(r, e5_obs)
    (out / "E12_summary.md").write_text(text, encoding="utf-8")
    _meta(out, "E12", {**r, "runtime_sec": round(time.time() - t0, 1)})
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["E11", "E12"])
    args = ap.parse_args()
    out = config.RESULTS_DIR / "pmdata"
    daily = pmdata_loader.load_pmdata()
    todo = [e.upper() for e in args.only]
    if "E11" in todo:
        run_e11(out, daily)
    if "E12" in todo:
        run_e12(out, daily)


if __name__ == "__main__":
    main()
