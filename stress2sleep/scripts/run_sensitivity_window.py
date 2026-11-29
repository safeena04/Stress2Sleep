"""Sensitivity analysis: re-run only E5 and E6 on PMData with a wider night window (default 18:00-10:00).

    python scripts/run_sensitivity_window.py              # window 18:00-10:00
    python scripts/run_sensitivity_window.py --end-hour 8

The primary rule stays 18:00-06:00. Here morning main sleeps (start 06:00-10:00, like p16's) count as nights; afternoon
naps still do not. Everything else (features, models, folds, seeds, tests) is the unchanged E5/E6 code. Results go to
results/pmdata_sensitivity_window_<end>/ and nothing in results/pmdata/ is touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--end-hour", type=int, default=10)
_ARGS, _ = _ap.parse_known_args()
os.environ["S2S_NIGHT_END_HOUR"] = str(_ARGS.end_hour)        # must be set before any app module is imported

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from app import config  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.features import build_features, labelled  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name + "_sens", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(end_hour: int = _ARGS.end_hour) -> Path:
    assert config.NIGHT_END_HOUR == end_hour and config.PMDATA_NIGHT_FILTER, "night window not applied"
    out = config.RESULTS_DIR / f"pmdata_sensitivity_window_{end_hour}"
    out.mkdir(parents=True, exist_ok=True)
    runner = _load("run_experiments")
    t0 = time.time()
    daily = pmdata_loader.load_pmdata()
    real = labelled(build_features(daily))
    print(f"window 18:00-{end_hour:02d}:00: {real['participant_id'].nunique()} participants, {len(real)} labelled nights",
          flush=True)
    e5 = runner.e5({"PMData": {0: real}})
    e5.round(4).to_csv(out / "E5_permutation_test.csv", index=False)
    oof: list = []
    tables, text, info = runner.e6({0: real}, source="pmdata", oof=oof)
    for name, df in tables.items():
        df.round(4).to_csv(out / f"{name}.csv", index=False)
    (out / "E6_summary.md").write_text(text, encoding="utf-8")
    oof_df = pd.concat(oof, ignore_index=True)
    oof_df.round(5).to_csv(out / "E6_oof_predictions.csv", index=False)
    log = _load("pmdata_night_filter_log").build_log()
    log.to_csv(out / "night_filter_log.csv", index=False)
    meta = {"label": "Sensitivity analysis (not the primary rule)", "night_window": f"18:00-{end_hour:02d}:00",
            "primary_window": "18:00-06:00", "labelled_nights": int(len(real)), "info": info,
            "runtime_sec": round(time.time() - t0, 1)}
    (out / "meta_sensitivity.json").write_text(json.dumps(meta, indent=2, default=str))
    print("done", out)
    return out


if __name__ == "__main__":
    main()
