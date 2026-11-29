"""Per participant: how many Fitbit sleep logs the night filter (start 18:00-06:00) drops, and how many nights remain.

    python scripts/pmdata_night_filter_log.py

Writes results/pmdata/night_filter_log.csv (counts are computed with the filter ON, whatever S2S_PMDATA_NIGHT_FILTER says;
the 'nights_*' columns compare the loader with the filter off and on).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config  # noqa: E402
from app.data import pmdata_loader  # noqa: E402


def build_log() -> pd.DataFrame:
    rep = pmdata_loader.night_filter_report()
    old_flag = config.PMDATA_NIGHT_FILTER
    try:
        config.PMDATA_NIGHT_FILTER = False
        before = pmdata_loader.load_pmdata().groupby("participant_id")["se_next"].count()
        config.PMDATA_NIGHT_FILTER = True
        after = pmdata_loader.load_pmdata().groupby("participant_id")["se_next"].count()
    finally:
        config.PMDATA_NIGHT_FILTER = old_flag
    rep["nights_with_se_next_before"] = rep["participant_id"].map(before).astype(int)
    rep["nights_with_se_next_after"] = rep["participant_id"].map(after).astype(int)
    rep = rep.rename(columns={"dropped_not_night": "logs_dropped_not_night"})
    return rep


def main():
    rep = build_log()
    rep.to_csv(config.RESULTS_DIR / "pmdata" / "night_filter_log.csv", index=False)
    tot = rep[["logs_total", "eligible", "logs_dropped_not_night", "kept_logs", "nights_with_se_next_before",
               "nights_with_se_next_after"]].sum()
    print(rep.to_string(index=False))
    print("TOTAL", tot.to_dict())


if __name__ == "__main__":
    main()
