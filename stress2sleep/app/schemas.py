"""Request and response models for the API."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class DayEntry(BaseModel):
    date: date
    stress: float = Field(..., ge=1, le=5, description="1 = very relaxed ... 5 = highly stressed")
    mood: Optional[float] = Field(None, ge=1, le=5)
    fatigue: Optional[float] = Field(None, ge=1, le=5, description="PMSys scale: 1 = always tired, 5 = very fresh")
    soreness: Optional[float] = Field(None, ge=1, le=5)
    readiness: Optional[float] = Field(None, ge=0, le=10)
    se_last_night: Optional[float] = Field(
        None, ge=0, le=100, description="Sleep efficiency (%) of the night that ended this morning"
    )


class PredictRequest(BaseModel):
    history: list[DayEntry] = Field(
        ..., min_length=1, description="Daily entries, oldest first. The LAST entry is today."
    )

    @field_validator("history")
    @classmethod
    def _unique_sorted(cls, v: list[DayEntry]):
        dates = [d.date for d in v]
        if len(set(dates)) != len(dates):
            raise ValueError("history has duplicate dates")
        return sorted(v, key=lambda d: d.date)


class PredictResponse(BaseModel):
    date: date
    predicted_se: float
    interval90: list[float]
    prob_se_below_threshold: float
    threshold: float
    model: str


class SyntheticRequest(BaseModel):
    n_participants: int = Field(16, ge=2, le=200)
    n_days: int = Field(150, ge=20, le=730)
    effect_scale: float = Field(1.0, ge=0, le=5, description="0 = null control (stress has no effect)")
    effect_shape: Literal["linear", "threshold"] = "linear"
    seed: int = 42
    save_csv: bool = False


class TrainRequest(BaseModel):
    source: Literal["synthetic", "pmdata"] = "synthetic"
    kind: Literal["ridge", "mixed_effects", "mixed_effects_anchored", "random_forest", "hgb", "hgb_monotone",
                  "mlp", "ensemble"] = Field(
        "hgb_monotone",
        description="'ensemble' stacks ridge, mixed_effects, random_forest, hgb_monotone and mlp (slow with "
                    "evaluate=true). 'mixed_effects_anchored' is the post-hoc variant of 'mixed_effects'.")
    feature_set: Literal["stress_only", "stress_baseline", "full"] = "stress_baseline"
    baseline_mode: Literal["expanding", "ewm", "shrunk"] = Field(
        "expanding",
        description="Personal SE baseline used as the anchor and as the se_baseline feature: mean of all past "
                    "nights (expanding), recency-weighted mean (ewm, half-life from config) or shrunk toward the "
                    "training mean for people with few nights (shrunk).")
    sample_weighting: Literal["none", "balanced", "poor_nights"] = Field(
        "none",
        description="balanced: each participant counts equally; poor_nights: nights with SE below the "
                    "threshold get weight 1 + poor_weight (rows are rescaled to mean weight 1).")
    poor_weight: float = Field(1.0, ge=0, le=10, description="lambda for sample_weighting='poor_nights'")
    evaluate: bool = True
    synthetic: Optional[SyntheticRequest] = None
    augment_ratio: float = Field(
        0.0, ge=0, le=5,
        description="Real sources only: add this many synthetic participants per real one, generated "
                    "from an SCM calibrated on the training data",
    )

    @model_validator(mode="after")
    def _check(self):
        if self.kind in {"mixed_effects", "mixed_effects_anchored"} and self.sample_weighting != "none":
            raise ValueError("sample weights are not applied to the mixed-effects models; use sample_weighting='none'")
        if self.source == "synthetic" and self.augment_ratio > 0:
            raise ValueError("augment_ratio only applies to real data (source='pmdata')")
        return self
