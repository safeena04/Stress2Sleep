"""Per-user what-if analysis on top of a fitted model."""
from __future__ import annotations

import pandas as pd

from app import config
from app.features import apply_today_stress
from app.modeling import STRESS_LEVELS, S2SModel


def what_if_report(model: S2SModel, today: pd.DataFrame, target: float = config.SE_GOOD_THRESHOLD) -> dict:
    """``today`` is a one-row feature frame (output of build_features)."""
    row = today.iloc[[0]]
    current = float(row["stress"].iloc[0])
    curve = model.what_if(row, STRESS_LEVELS)[0]
    p_now, lo, hi = (float(v[0]) for v in model.predict_interval(row))
    reach = [float(lv) for lv, se in zip(STRESS_LEVELS, curve) if se >= target]
    gain_minus1 = None
    if current >= 2:
        gain_minus1 = float(model.predict(apply_today_stress(row, current - 1))[0] - p_now)
    return {
        "current_stress": current,
        "predicted_se": round(p_now, 2),
        "interval90": [round(lo, 2), round(hi, 2)],
        "curve": [{"stress": float(lv), "predicted_se": round(float(se), 2)} for lv, se in zip(STRESS_LEVELS, curve)],
        "gain_if_stress_minus1": None if gain_minus1 is None else round(gain_minus1, 2),
        "target_se": target,
        "max_stress_reaching_target": max(reach) if reach else None,
        "note": "Model-based what-if, not a causal guarantee: it shows how the model's prediction moves "
                "when only today's stress changes.",
    }
