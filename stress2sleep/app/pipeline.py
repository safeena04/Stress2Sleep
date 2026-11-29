"""Glue between data sources, features, training and evaluation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from app import config
from app.data import pmdata_loader
from app.data.synthetic import SCMConfig, calibrate_from_real, generate
from app.evaluation import block_permutation_importance, participant_cv, temporal_split
from app.features import BASELINE_FEATURES, CONTEXT_FEATURES, LAG_FEATURES, STRESS_FEATURES, build_features, labelled
from app.modeling import S2SModel

IMPORTANCE_BLOCKS = {
    "today_stress_features": STRESS_FEATURES,
    "yesterday_stress": LAG_FEATURES,
    "personal_se_baseline": BASELINE_FEATURES,
    "context": CONTEXT_FEATURES,
}


def load_daily(source: str, scm: SCMConfig | None = None) -> pd.DataFrame:
    if source == "synthetic":
        return generate(scm or SCMConfig())
    if source == "pmdata":
        return pmdata_loader.load_pmdata()
    raise ValueError(f"unknown source {source!r}")


def make_augmenter(ratio: float, seed: int = config.RANDOM_STATE):
    """Return f(train_rows) -> synthetic rows from an SCM calibrated on train_rows only."""
    if ratio <= 0:
        return None

    def _augment(train: pd.DataFrame) -> pd.DataFrame:
        cfg = calibrate_from_real(train)
        n = max(1, int(round(ratio * train["participant_id"].nunique())))
        syn = generate(replace(cfg, n_participants=n, seed=seed), prefix="aug")
        feats = labelled(build_features(syn))
        return feats.drop(columns=[c for c in feats.columns if c.startswith("true_")])

    return _augment


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, float):
        return None if np.isnan(d) else round(d, 4)
    return d


def train_and_report(daily: pd.DataFrame, kind: str, feature_set: str, evaluate: bool = True,
                     augment_ratio: float = 0.0, source: str = "synthetic", baseline_mode: str = "expanding",
                     sample_weighting: str = "none", poor_weight: float = 1.0) -> tuple[S2SModel, dict]:
    feats = labelled(build_features(daily))
    if feats["participant_id"].nunique() < 3:
        raise ValueError("need at least 3 participants with labelled nights")
    kwargs = {"kind": kind, "feature_set": feature_set, "baseline_mode": baseline_mode,
              "sample_weighting": sample_weighting, "poor_weight": poor_weight}
    augment = make_augmenter(augment_ratio)
    report: dict = {
        "source": source,
        "data": pmdata_loader.describe(feats),
        "augment_ratio": augment_ratio,
    }
    if evaluate:
        cv = participant_cv(feats, kwargs, augment_fn=augment)
        report["participant_held_out"] = cv["metrics"]
        if kind == "ensemble":  # mean stacking weights over the held-out folds (each fold fits its own weights)
            fold_w = pd.DataFrame([fi["ensemble_weights"] for fi in cv["fold_info"]])
            report["ensemble_weights_cv_mean"] = fold_w.mean().to_dict()
        report["baselines_participant_held_out"] = {
            b: participant_cv(feats, {"kind": b})["metrics"] for b in ("personal_baseline", "last_night")
        }
        report["temporal_split"] = temporal_split(feats, kwargs)["metrics"]
    train = feats if augment is None else pd.concat([feats, augment(feats)], ignore_index=True)
    model = S2SModel(**kwargs).fit(train)
    report["model"] = model.summary()
    if kind == "ensemble":
        report["ensemble_weights"] = dict(model.ensemble_weights)  # weights of the final model fitted on all data
    report["importance_in_sample"] = block_permutation_importance(model, feats, IMPORTANCE_BLOCKS)
    return model, _round(report)
