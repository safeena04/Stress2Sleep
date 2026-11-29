"""Stress2Sleep API: forecast tonight's sleep efficiency from today's stress.

Run:  uvicorn app.main:app --reload     then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from app import config, registry
from app.data import pmdata_loader
from app.data.synthetic import SCMConfig, generate
from app.explain import what_if_report
from app.features import build_features
from app.pipeline import load_daily, train_and_report
from app.schemas import PredictRequest, PredictResponse, SyntheticRequest, TrainRequest

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Stress2Sleep",
    version="1.0.0",
    description="Leakage-free, monotone forecasting of next-night sleep efficiency from daily stress.",
)
_state: dict = {"model": registry.load_model()}


def _require_model():
    if _state["model"] is None:
        raise HTTPException(409, "No trained model yet. POST /train first.")
    return _state["model"]


def _history_to_features(req: PredictRequest) -> pd.DataFrame:
    rows = [
        {
            "participant_id": "api_user",
            "date": pd.Timestamp(d.date),
            "stress": d.stress,
            "mood": d.mood,
            "fatigue": d.fatigue,
            "soreness": d.soreness,
            "readiness": d.readiness,
            "se_prev": d.se_last_night,
            "se_next": None,
        }
        for d in req.history
    ]
    daily = pd.DataFrame(rows)
    for c in ["mood", "fatigue", "soreness", "readiness", "se_prev", "se_next"]:
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    feats = build_features(daily)
    return feats[feats["date"] == feats["date"].max()].reset_index(drop=True)


@app.get("/health")
def health():
    m = _state["model"]
    return {"status": "ok", "model_loaded": m is not None, "model": m.summary() if m else None}


@app.get("/dataset/info")
def dataset_info():
    """Summary of the PMData files found on disk (if any)."""
    try:
        daily = pmdata_loader.load_pmdata()
    except FileNotFoundError as e:
        return {"pmdata_available": False, "detail": str(e), "expected_dir": str(config.RAW_PMDATA_DIR)}
    return {"pmdata_available": True, **pmdata_loader.describe(daily)}


@app.post("/synthetic/generate")
def synthetic_generate(req: SyntheticRequest):
    cfg = SCMConfig(n_participants=req.n_participants, n_days=req.n_days, effect_scale=req.effect_scale,
                    effect_shape=req.effect_shape, seed=req.seed)
    daily = generate(cfg)
    out = {"config": cfg.to_dict(), **pmdata_loader.describe(daily),
           "true_mean_gain_if_stress_minus1": round(float(daily["true_gain_minus1"].mean()), 3),
           "preview": json.loads(daily.head(5).round(dict.fromkeys(daily.select_dtypes("number").columns, 2))
                                 .to_json(orient="records", date_format="iso"))}
    if req.save_csv:
        path = config.PROCESSED_DIR / f"synthetic_seed{req.seed}.csv"
        daily.to_csv(path, index=False)
        out["saved_to"] = str(path)
    return out


@app.post("/train")
def train(req: TrainRequest):
    scm = None
    if req.source == "synthetic":
        s = req.synthetic or SyntheticRequest()
        scm = SCMConfig(n_participants=s.n_participants, n_days=s.n_days, effect_scale=s.effect_scale,
                        effect_shape=s.effect_shape, seed=s.seed)
    try:
        daily = load_daily(req.source, scm)
        model, report = train_and_report(daily, req.kind, req.feature_set, req.evaluate,
                                         req.augment_ratio, req.source, req.baseline_mode,
                                         req.sample_weighting, req.poor_weight)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    registry.save(model, report)
    _state["model"] = model
    return report


@app.get("/metrics")
def metrics():
    rep = registry.load_report()
    if rep is None:
        raise HTTPException(404, "No training report yet. POST /train first.")
    return rep


def _verdict_line(summary_md: str) -> str | None:
    """The sentence under '## Verdict' in E6_summary.md."""
    lines = summary_md.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "## Verdict":
            return next((ln.strip() for ln in lines[i + 1:] if ln.strip()), None)
    return None


@app.get("/models/compare")
def models_compare(source: Literal["synthetic", "pmdata"] = Query("synthetic")):
    """Saved result of experiment E6 (five-model comparison) for one data source.

    Returns the comparison table and the written verdict. 404 until
    ``python scripts/run_experiments.py [--source pmdata] --only E6`` has been run."""
    out_dir = config.RESULTS_DIR / source
    csv_path, md_path = out_dir / "E6_model_comparison.csv", out_dir / "E6_summary.md"
    if not (csv_path.exists() and md_path.exists()):
        flag = "" if source == "synthetic" else " --source pmdata"
        raise HTTPException(404, f"E6 has not been run for source '{source}'. "
                                 f"Run: python scripts/run_experiments.py{flag} --only E6")
    table = pd.read_csv(csv_path)
    summary = md_path.read_text(encoding="utf-8")
    return {"source": source, "verdict": _verdict_line(summary),
            "comparison": json.loads(table.to_json(orient="records")), "summary_md": summary}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = _require_model()
    today = _history_to_features(req)
    p, lo, hi = model.predict_interval(today)
    return PredictResponse(
        date=today["date"].iloc[0].date(),
        predicted_se=round(float(p[0]), 2),
        interval90=[round(float(lo[0]), 2), round(float(hi[0]), 2)],
        prob_se_below_threshold=round(float(model.prob_poor(today)[0]), 3),
        threshold=config.SE_GOOD_THRESHOLD,
        model=f"{model.kind}/{model.feature_set}",
    )


@app.post("/what-if")
def what_if(req: PredictRequest):
    model = _require_model()
    return what_if_report(model, _history_to_features(req))
