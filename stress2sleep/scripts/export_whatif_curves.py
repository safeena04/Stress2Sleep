"""Save the what-if curves needed for figure 3 (hgb vs hgb_monotone for one PMData participant).

The figure script (make_figures.py) only reads saved CSVs, and the what-if curves were not saved by the
experiments, so this small helper fits the two models once and writes results/pmdata/whatif_curves.csv.

    python scripts/export_whatif_curves.py                  # the participant with the most labelled nights
    python scripts/export_whatif_curves.py --participant p06

Both models are fitted WITHOUT the displayed participant (leave-one-participant-out, as in the evaluation) and
describe the model, not a causal effect of stress on sleep.
"""
from __future__ import annotations

import argparse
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
from app.modeling import STRESS_LEVELS, S2SModel  # noqa: E402

MODELS = [("hgb", "Boosting, unconstrained"), ("hgb_monotone", "Boosting, monotone")]


def default_participant(feats: pd.DataFrame) -> str:
    """Selection rule fixed in advance (not by how the curve looks): the participant with the most labelled nights."""
    counts = feats.groupby("participant_id").size()
    return str(counts.sort_values(ascending=False, kind="stable").index[0])


def whatif_table(feats: pd.DataFrame, participant: str) -> pd.DataFrame:
    train, test = feats[feats["participant_id"] != participant], feats[feats["participant_id"] == participant]
    if test.empty:
        raise ValueError(f"unknown participant {participant!r}")
    rows = []
    for kind, label in MODELS:
        m = S2SModel(kind=kind, feature_set="stress_baseline").fit(train, calibrate=False)
        curves = m.what_if(test)                                  # rows x stress levels
        for j, lv in enumerate(STRESS_LEVELS):
            c = curves[:, j]
            rows.append({"participant_id": participant, "model": kind, "model_label": label, "stress_level": lv,
                         "pred_se_mean": float(np.mean(c)), "pred_se_q10": float(np.quantile(c, 0.1)),
                         "pred_se_q90": float(np.quantile(c, 0.9)), "n_days": int(len(test))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", default=None)
    args = ap.parse_args()
    feats = labelled(build_features(pmdata_loader.load_pmdata()))
    pid = args.participant or default_participant(feats)
    out = whatif_table(feats, pid)
    path = config.RESULTS_DIR / "pmdata" / "whatif_curves.csv"
    out.round(4).to_csv(path, index=False)
    print(f"wrote {path} for {pid} ({int(out['n_days'].iloc[0])} days)")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
