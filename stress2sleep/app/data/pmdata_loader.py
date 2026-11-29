"""Load the two PMData files we need into one nightly table.

Expected layout (only these files are needed)::

    data/raw/pmdata/
        p01/pmsys/wellness.csv
        p01/fitbit/sleep.json
        p02/...

Output: one row per participant-day ``d`` with

* ``stress``  - today's stress, 1 (very relaxed) .. 5 (highly stressed)
* ``mood``, ``fatigue``, ``soreness``, ``readiness`` - PMSys values as given
* ``se_prev`` - SE of the night that ENDED on the morning of day d
* ``se_next`` - SE of the night that STARTS on the evening of day d (target)

SE is computed as 100 * minutesAsleep / timeInBed (the base paper's
definition); Fitbit's own ``efficiency`` field is undocumented and not used.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from app import config

log = logging.getLogger(__name__)

WELLNESS_COLS = ["stress", "mood", "fatigue", "soreness", "readiness"]


def _participant_dirs(root: Path) -> list[Path]:
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("p"))
    if not dirs:
        raise FileNotFoundError(
            f"No participant folders (p01, p02, ...) found in {root}. "
            "Run scripts/download_pmdata.py first."
        )
    return dirs


def read_wellness(path: Path, tz: str = config.PMDATA_TIMEZONE) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "stress" not in df.columns:
        raise ValueError(f"{path} has no 'stress' column; columns are {list(df.columns)}")
    time_col = next((c for c in ("effective_time_frame", "date", "timestamp") if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"{path} has no timestamp column")
    ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    try:
        ts = ts.dt.tz_convert(tz)
    except Exception:  # pragma: no cover - unknown tz string
        pass
    df["date"] = ts.dt.tz_localize(None).dt.normalize()
    keep = ["date"] + [c for c in WELLNESS_COLS if c in df.columns]
    df = df[keep].dropna(subset=["date"])
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Several reports on one day -> average them.
    return df.groupby("date", as_index=False).mean(numeric_only=True)


def is_night_start(start, start_hour: int = config.NIGHT_START_HOUR, end_hour: int = config.NIGHT_END_HOUR) -> bool:
    """True if a local start time lies in [start_hour:00, 24:00) or [00:00, end_hour:00) (default 18:00 to 06:00).
    A missing or unparseable start time cannot be shown to be a night, so it is not one."""
    ts = pd.to_datetime(start, errors="coerce")
    if pd.isna(ts):
        return False
    return bool(ts.hour >= start_hour or ts.hour < end_hour)


def read_sleep(path: Path, min_tib: float = config.MIN_TIME_IN_BED_MIN, night_filter: bool | None = None) -> pd.DataFrame:
    """Nightly SE table of one participant. With the night filter (default ``config.PMDATA_NIGHT_FILTER``) only logs that
    start between 18:00 and 06:00 local time are nights; the others (daytime naps Fitbit marked as main sleep) are dropped.
    ``df.attrs['night_filter']`` holds the counts: logs_total, eligible (passed the main-sleep / time-in-bed / date checks),
    dropped_not_night, kept_logs."""
    night_filter = config.PMDATA_NIGHT_FILTER if night_filter is None else night_filter
    with open(path, "r", encoding="utf-8") as fh:
        logs = json.load(fh)
    if isinstance(logs, dict):  # some exports wrap the list
        logs = logs.get("sleep", [])
    rows, eligible, dropped = [], 0, 0
    for item in logs:
        main = item.get("mainSleep", item.get("isMainSleep", True))
        if main is False:
            continue
        tib = item.get("timeInBed")
        asleep = item.get("minutesAsleep")
        date = item.get("dateOfSleep")
        if tib is None or asleep is None or date is None or tib < min_tib:
            continue
        eligible += 1
        if night_filter and not is_night_start(item.get("startTime")):
            dropped += 1
            continue
        rows.append(
            {
                "night_end": pd.to_datetime(date).normalize(),
                "time_in_bed": float(tib),
                "minutes_asleep": float(asleep),
                "minutes_awake": float(item.get("minutesAwake", np.nan)),
                "minutes_to_fall_asleep": float(item.get("minutesToFallAsleep", np.nan)),
            }
        )
    counts = {"logs_total": int(len(logs)), "eligible": int(eligible), "dropped_not_night": int(dropped),
              "kept_logs": int(len(rows))}
    sl = pd.DataFrame(rows)
    if sl.empty:
        out = pd.DataFrame(columns=["night_end", "se", "time_in_bed"])
        out.attrs["night_filter"] = counts
        return out
    # Two main sleeps ending on the same date -> keep the longest.
    sl = sl.sort_values("time_in_bed").groupby("night_end", as_index=False).last()
    sl["se"] = 100.0 * sl["minutes_asleep"] / sl["time_in_bed"]
    out = sl[(sl["se"] > 0) & (sl["se"] <= 100)].reset_index(drop=True)
    out.attrs["night_filter"] = counts
    return out


def night_filter_report(root: Path | str = config.RAW_PMDATA_DIR) -> pd.DataFrame:
    """Per participant: how many sleep logs the night filter drops (computed with the filter ON, whatever the flag)."""
    rows = []
    for pdir in _participant_dirs(Path(root)):
        spath = pdir / "fitbit" / "sleep.json"
        if not spath.exists():
            continue
        c = read_sleep(spath, night_filter=True).attrs["night_filter"]
        rows.append({"participant_id": pdir.name, **c})
    return pd.DataFrame(rows)


def load_pmdata(
    root: Path | str = config.RAW_PMDATA_DIR,
    stress_higher_is_relaxed: bool = config.PMDATA_STRESS_HIGHER_IS_RELAXED,
) -> pd.DataFrame:
    root = Path(root)
    frames = []
    for pdir in _participant_dirs(root):
        wpath = pdir / "pmsys" / "wellness.csv"
        spath = pdir / "fitbit" / "sleep.json"
        if not (wpath.exists() and spath.exists()):
            log.warning("Skipping %s: missing wellness.csv or sleep.json", pdir.name)
            continue
        w = read_wellness(wpath)
        sl_all = read_sleep(spath)
        c = sl_all.attrs.get("night_filter", {})
        log.info("%s: %d sleep logs, %d eligible, %d dropped by the night filter (start not 18:00-06:00), %d kept",
                 pdir.name, c.get("logs_total", 0), c.get("eligible", 0), c.get("dropped_not_night", 0),
                 c.get("kept_logs", 0))
        s = sl_all[["night_end", "se"]]
        # se_next: the night d -> d+1 ends on d+1. se_prev: the night ending on d.
        nxt = s.assign(date=s["night_end"] - pd.Timedelta(days=1)).rename(columns={"se": "se_next"})
        prv = s.rename(columns={"night_end": "date", "se": "se_prev"})
        df = w.merge(nxt[["date", "se_next"]], on="date", how="left")
        df = df.merge(prv[["date", "se_prev"]], on="date", how="left")
        df.insert(0, "participant_id", pdir.name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No usable participant data under {root}")
    out = pd.concat(frames, ignore_index=True)

    if stress_higher_is_relaxed:
        # Sanity check before flipping: on the McLean scale stress and mood
        # both run "higher = better", so they should correlate positively.
        if {"stress", "mood"} <= set(out.columns):
            rho = out[["stress", "mood"]].corr(method="spearman").iloc[0, 1]
            log.info("Spearman(raw stress, mood) = %.2f (positive expected if 5 = relaxed)", rho)
            if rho < 0:
                log.warning(
                    "Raw stress correlates NEGATIVELY with mood (%.2f). Your copy may already use "
                    "5 = highly stressed; set S2S_PMDATA_STRESS_HIGHER_IS_RELAXED=false.", rho
                )
        out["stress"] = 6.0 - out["stress"]
    out = out.sort_values(["participant_id", "date"]).reset_index(drop=True)
    return out


def describe(df: pd.DataFrame) -> dict:
    labelled = df.dropna(subset=["stress", "se_next"])
    return {
        "participants": int(df["participant_id"].nunique()),
        "days": int(len(df)),
        "labelled_nights": int(len(labelled)),
        "se_mean": round(float(labelled["se_next"].mean()), 2) if len(labelled) else None,
        "se_sd": round(float(labelled["se_next"].std()), 2) if len(labelled) else None,
        "stress_mean": round(float(labelled["stress"].mean()), 2) if len(labelled) else None,
        "poor_se_rate": round(float((labelled["se_next"] < config.SE_GOOD_THRESHOLD).mean()), 3)
        if len(labelled) else None,
    }
