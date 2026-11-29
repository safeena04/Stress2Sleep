"""Re-run E6 on PMData, unchanged (same folds, seeds and settings), and keep the out-of-fold prediction of every row.

    python scripts/export_e6_oof.py

Writes results/pmdata/E6_oof_predictions.csv and results/pmdata/E6_oof_check.json. It does NOT overwrite any existing
E6 table; it checks that the pooled and per-participant MAEs of the re-run reproduce the saved tables.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.features import build_features, labelled  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOL = 5.5e-5  # the saved tables are rounded to 4 decimals


def load_runner():
    spec = importlib.util.spec_from_file_location("run_experiments_for_oof", ROOT / "scripts" / "run_experiments.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_against_saved(oof: pd.DataFrame, out_dir: Path) -> dict:
    """Pooled MAE per model and per-participant MAE of the re-run vs the saved E6 tables."""
    comp = pd.read_csv(out_dir / "E6_model_comparison.csv").set_index("model")
    per = pd.read_csv(out_dir / "E6_per_participant_mae.csv").set_index("participant_id")
    err = (oof["se_next"] - oof["oof_pred"]).abs()
    pooled = err.groupby(oof["model"]).mean()
    per_new = err.groupby([oof["model"], oof["participant_id"]]).mean().unstack(0)
    rows = {}
    for m in comp.index:
        d_pool = abs(float(pooled[m]) - float(comp.loc[m, "mae_mean"]))
        d_per = float((per_new[m] - per[m].reindex(per_new.index)).abs().max())
        rows[m] = {"pooled_mae_rerun": float(pooled[m]), "pooled_mae_saved": float(comp.loc[m, "mae_mean"]),
                   "abs_diff_pooled": d_pool, "max_abs_diff_per_participant": d_per,
                   "reproduced": bool(d_pool <= TOL and d_per <= TOL)}
    return {"models": rows, "all_reproduced": all(r["reproduced"] for r in rows.values()), "tolerance": TOL}


def main():
    out_dir = config.RESULTS_DIR / "pmdata"
    runner = load_runner()
    real = labelled(build_features(pmdata_loader.load_pmdata()))
    collected: list = []
    runner.e6({0: real}, source="pmdata", oof=collected)           # tables/text returned are discarded: nothing is overwritten
    oof = pd.concat(collected, ignore_index=True)
    oof.round(5).to_csv(out_dir / "E6_oof_predictions.csv", index=False)
    chk = check_against_saved(oof, out_dir)
    (out_dir / "E6_oof_check.json").write_text(json.dumps(chk, indent=2))
    print(json.dumps({m: (round(r["pooled_mae_rerun"], 4), r["reproduced"]) for m, r in chk["models"].items()}))
    print("ALL REPRODUCED" if chk["all_reproduced"] else "MISMATCH - investigate", flush=True)
    return chk


if __name__ == "__main__":
    main()
