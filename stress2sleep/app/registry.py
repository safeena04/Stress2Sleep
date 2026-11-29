"""Save and load the trained model and its training report."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib

from app import config
from app.modeling import S2SModel

MODEL_PATH = config.MODELS_DIR / "current_model.joblib"
REPORT_PATH = config.RESULTS_DIR / "last_train_report.json"


def save(model: S2SModel, report: dict) -> None:
    report = {**report, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    joblib.dump(model, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float))


def load_model() -> S2SModel | None:
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_report() -> dict | None:
    return json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else None
