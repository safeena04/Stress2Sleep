"""Central configuration for Stress2Sleep.

Every value here can be overridden with an environment variable of the same
name prefixed by ``S2S_`` (for example ``S2S_SE_GOOD_THRESHOLD=80``).
"""
from __future__ import annotations

import os
from pathlib import Path


def _env(name: str, default):
    raw = os.getenv(f"S2S_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "y"}
    return type(default)(raw)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PMDATA_DIR = Path(_env("PMDATA_DIR", str(DATA_DIR / "raw" / "pmdata")))
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LIFESNAPS_DIR = Path(_env("LIFESNAPS_DIR", str(DATA_DIR / "raw" / "lifesnaps")))  # daily/hourly LifeSnaps CSVs (E14)
MMASH_DIR = Path(_env("MMASH_DIR", str(DATA_DIR / "raw" / "mmash")))  # folder with user_1 ... user_22 (E13)

# Sleep efficiency (%) at or above this is "good"; below it is "disrupted".
SE_GOOD_THRESHOLD: float = _env("SE_GOOD_THRESHOLD", 85.0)

# PMSys follows the McLean wellness questionnaire: stress 1 = highly stressed,
# 5 = very relaxed. Internally we always use "higher = MORE stress", so the
# loader flips the PMData value when this flag is True. Check PMData's
# wellness info file and set S2S_PMDATA_STRESS_HIGHER_IS_RELAXED=false if
# your copy uses the opposite direction.
PMDATA_STRESS_HIGHER_IS_RELAXED: bool = _env("PMDATA_STRESS_HIGHER_IS_RELAXED", True)

# Wellness timestamps are UTC; PMData was collected in Norway.
PMDATA_TIMEZONE: str = _env("PMDATA_TIMEZONE", "Europe/Oslo")

# A sleep log shorter than this (minutes in bed) is treated as a nap and dropped.
MIN_TIME_IN_BED_MIN: float = _env("MIN_TIME_IN_BED_MIN", 180.0)

# Data definition: a sleep log counts as a NIGHT only if its local startTime is in [NIGHT_START_HOUR:00, 24:00) or
# [00:00, NIGHT_END_HOUR:00), i.e. between 18:00 and 06:00. Daytime naps flagged as "main sleep" by Fitbit are then not
# nights. Set S2S_PMDATA_NIGHT_FILTER=false for the earlier behaviour (every main sleep >= MIN_TIME_IN_BED_MIN counts).
PMDATA_NIGHT_FILTER: bool = _env("PMDATA_NIGHT_FILTER", True)
NIGHT_START_HOUR: int = _env("NIGHT_START_HOUR", 18)
NIGHT_END_HOUR: int = _env("NIGHT_END_HOUR", 6)

# Stress level counted as "high" for the high-stress streak feature.
HIGH_STRESS_LEVEL: float = _env("HIGH_STRESS_LEVEL", 4.0)

# Personal-baseline weighting (pre-declared defaults; E7 reports a sensitivity grid around them).
BASELINE_HALFLIFE_DAYS: float = _env("BASELINE_HALFLIFE_DAYS", 7.0)  # EWMA half-life of past-night SE
SHRINK_K: float = _env("SHRINK_K", 7.0)  # pseudo-nights of population mean in the shrunk baseline

RANDOM_STATE: int = _env("RANDOM_STATE", 42)
CONFORMAL_ALPHA: float = _env("CONFORMAL_ALPHA", 0.10)  # 90% intervals

for _d in (PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
