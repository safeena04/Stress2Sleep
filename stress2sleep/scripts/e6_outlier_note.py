"""Who is the PMData participant with an MAE of about 10 SE points, and what does E6 look like without them?

    python scripts/e6_outlier_note.py

Reads the saved E6 tables and E6_oof_predictions.csv plus the raw PMData files of that one participant; writes
results/pmdata/E6_outlier_sensitivity.csv and results/pmdata/E6_outlier_facts.json. The participant is NOT removed
from any analysis: the second table is a sensitivity line only.
"""
from __future__ import annotations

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


def find_outlier(per: pd.DataFrame, reference: str = "personal_baseline") -> str:
    """Participant with the largest per-participant MAE of the reference model."""
    return str(per.set_index("participant_id")[reference].idxmax())


def pooled_with_without(oof: pd.DataFrame, pid: str) -> pd.DataFrame:
    """Pooled MAE per model over all participants and over all except ``pid`` (out-of-fold predictions as saved: the
    models are NOT refitted, so ``pid``'s two nights were still in the training data of the other folds)."""
    err = (oof["se_next"] - oof["oof_pred"]).abs()
    keep = oof["participant_id"] != pid
    t = pd.DataFrame({"pooled_mae_all": err.groupby(oof["model"]).mean(),
                      "pooled_mae_without": err[keep].groupby(oof.loc[keep, "model"]).mean()})
    base = "personal_baseline"
    t["minus_baseline_all"] = t["pooled_mae_all"] - t.loc[base, "pooled_mae_all"]
    t["minus_baseline_without"] = t["pooled_mae_without"] - t.loc[base, "pooled_mae_without"]
    t["n_rows_all"] = int(oof[oof["model"] == base].shape[0])
    t["n_rows_without"] = int(oof[keep & (oof["model"] == base)].shape[0])
    return t.reset_index().rename(columns={"index": "model"})


def raw_facts(pid: str) -> dict:
    """Nights, SE values and data problems of one participant, straight from the raw files and the loader."""
    root = config.RAW_PMDATA_DIR / pid
    well = pd.read_csv(root / "pmsys" / "wellness.csv")
    logs = json.loads((root / "fitbit" / "sleep.json").read_text(encoding="utf-8"))
    sl = pd.DataFrame([{"date_of_sleep": it.get("dateOfSleep"), "start": it.get("startTime"), "end": it.get("endTime"),
                        "time_in_bed_min": it.get("timeInBed"), "minutes_asleep": it.get("minutesAsleep"),
                        "type": it.get("type")} for it in logs])
    sl["se"] = 100.0 * sl["minutes_asleep"] / sl["time_in_bed_min"]
    sl["start_hour"] = pd.to_datetime(sl["start"]).dt.hour
    daily = pmdata_loader.load_pmdata()
    feats = labelled(build_features(daily))
    mine = feats[feats["participant_id"] == pid]
    others = feats[feats["participant_id"] != pid].groupby("participant_id")["se_next"].count()
    counts = daily.groupby("participant_id").agg(days=("date", "size"), nights=("se_next", "count"))
    return {
        "participant": pid, "wellness_reports": int(len(well)), "sleep_logs_total": int(len(sl)),
        "daily_rows": int((daily["participant_id"] == pid).sum()),
        "nights_with_se_next": int(daily.loc[daily["participant_id"] == pid, "se_next"].notna().sum()),
        "labelled_nights": int(len(mine)),
        "labelled_se": [round(float(v), 1) for v in mine["se_next"]],
        "labelled_dates": [str(d.date()) for d in mine["date"]],
        "other_participants_labelled_nights_min_median_max": [int(others.min()), int(others.median()), int(others.max())],
        "sleep_logs": sl.round(1).to_dict(orient="records"),
        "logs_starting_between_08_and_18": int(((sl["start_hour"] >= 8) & (sl["start_hour"] < 18)).sum()),
        "logs_overnight": int(((sl["start_hour"] >= 18) | (sl["start_hour"] < 5)).sum()),
        "all_participants_nights": counts["nights"].to_dict(),
    }


def main(participant: str | None = None):
    out = config.RESULTS_DIR / "pmdata"
    per = pd.read_csv(out / "E6_per_participant_mae.csv")
    pid = participant or find_outlier(per)
    oof = pd.read_csv(out / "E6_oof_predictions.csv", parse_dates=["date"])
    t = pooled_with_without(oof, pid)
    t.insert(0, "excluded_participant", pid)
    t.round(4).to_csv(out / "E6_outlier_sensitivity.csv", index=False)
    facts = raw_facts(pid)
    p = oof[(oof["participant_id"] == pid) & (oof["model"] == "personal_baseline")].sort_values("date")
    facts["personal_baseline_predictions"] = [{"date": str(d.date()), "se_next": float(y), "pred": float(q)}
                                              for d, y, q in zip(p["date"], p["se_next"], p["oof_pred"])]
    (out / "E6_outlier_facts.json").write_text(json.dumps(facts, indent=2, default=str))
    print(json.dumps({k: v for k, v in facts.items() if k not in {"sleep_logs", "all_participants_nights"}}, indent=1))
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", default=None, help="default: the participant with the largest baseline MAE")
    main(ap.parse_args().participant)
