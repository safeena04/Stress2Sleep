"""Models: baselines, ridge, and (monotone) gradient boosting, with
cross-conformal prediction intervals and what-if predictions."""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from scipy.optimize import nnls
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import config
from app.features import FEATURE_SETS, apply_today_stress, monotonic_constraints

ENSEMBLE_MEMBERS = ["ridge", "mixed_effects", "random_forest", "hgb_monotone", "mlp"]
BASELINE_KINDS = {"population_mean", "personal_baseline", "last_night",
                  "personal_baseline_ewm", "personal_baseline_shrunk"}
MODEL_KINDS = ["population_mean", "personal_baseline", "personal_baseline_ewm", "personal_baseline_shrunk",
               "last_night", "ridge", "mixed_effects", "mixed_effects_anchored", "random_forest", "hgb", "hgb_monotone", "mlp",
               "ensemble"]
BASELINE_MODES = ["expanding", "ewm", "shrunk"]
SAMPLE_WEIGHTINGS = ["none", "balanced", "poor_nights"]
GROUPED_KINDS = {"mixed_effects", "mixed_effects_anchored"}  # estimators whose fit/predict take participant ids
STRESS_LEVELS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


class MixedEffectsRegressor:
    """Linear mixed model: fixed effects = the features, random intercept + random slope on
    ``stress_dev`` per participant (``re_formula="~stress_dev"``), fitted with statsmodels MixedLM.

    Imputation medians and standardisation come from the training data only. Participants seen in
    training get fixed effects + their BLUP random effects; unseen participants get fixed effects only.
    If the random-slope model fails or does not converge, a random-intercept model is fitted instead;
    ``re_structure_`` records which one was used ("slope", "intercept" or "fixed_only").
    """

    def __init__(self, features: list[str], slope_feature: str = "stress_dev"):
        self.features = list(features)
        self.slope_feature = slope_feature
        self.re_structure_: str | None = None
        self.fit_notes_: list[str] = []
        self.re_summary_: dict = {}

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.features].to_numpy(dtype=float)
        A = np.where(np.isnan(A), self.median_, A)  # training medians only
        return (A - self.mean_) / self.scale_

    def _design(self, X: pd.DataFrame):
        Z = self._prep(X)
        fixed = np.column_stack([np.ones(len(Z)), Z[:, self.keep_]])
        cols = [np.ones(len(Z))]
        if self._has_slope:
            cols.append(Z[:, self.features.index(self.slope_feature)])
        return fixed, np.column_stack(cols)

    def fit(self, X: pd.DataFrame, y, groups) -> "MixedEffectsRegressor":
        import warnings

        from statsmodels.regression.mixed_linear_model import MixedLM
        from statsmodels.tools.sm_exceptions import ConvergenceWarning

        A = X[self.features].to_numpy(dtype=float)
        self.median_ = np.nanmedian(A, axis=0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        A = np.where(np.isnan(A), self.median_, A)
        self.mean_ = A.mean(axis=0)
        sd = A.std(axis=0)
        self.scale_ = np.where(sd > 1e-9, sd, 1.0)
        self.keep_ = np.where(sd > 1e-9)[0]  # drop constant columns
        y = np.asarray(y, dtype=float)
        g = np.asarray(groups)
        self.fixed_params_ = None
        self.random_effects_: dict = {}
        self.fit_notes_ = []
        self.re_summary_ = {}
        attempts = ["slope", "intercept"] if self.slope_feature in self.features else ["intercept"]
        for structure in attempts:
            self._has_slope = structure == "slope"
            fixed, re = self._design(X)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = MixedLM(y, fixed, groups=g, exog_re=re).fit(reml=True, method=["lbfgs", "powell"])
                conv_warn = sorted({str(w.message)[:60] for w in caught if issubclass(w.category, ConvergenceWarning)})
                # Warnings (optimizer retry, non-PD Hessian at a variance boundary) only affect standard
                # errors, which we do not use; fall back only if the fit itself failed.
                if not res.converged or not np.all(np.isfinite(res.fe_params)):
                    raise RuntimeError("not converged")
                if conv_warn:
                    self.fit_notes_.append(f"{structure} model converged with warnings: {conv_warn}")
                self._record_re_summary(res, structure)
                self.fixed_params_ = np.asarray(res.fe_params, dtype=float)
                self.random_effects_ = {k: np.asarray(v, dtype=float) for k, v in res.random_effects.items()}
                self.re_structure_ = structure
                break
            except Exception as exc:  # noqa: BLE001 - any failure triggers the documented fallback
                self.fit_notes_.append(f"{structure} model failed: {exc}")
        if self.fixed_params_ is None:  # last resort: plain least squares, no random effects
            self._has_slope = False
            fixed, _ = self._design(X)
            self.fixed_params_ = np.linalg.lstsq(fixed, y, rcond=None)[0]
            self.re_structure_ = "fixed_only"
            self.fit_notes_.append("fell back to fixed effects only")
        return self

    def _record_re_summary(self, res, structure: str):
        """Estimated random-effect spread, in raw units (SE points; slope per 1 stress level)."""
        cov = np.atleast_2d(np.asarray(res.cov_re, dtype=float))
        summary = {"intercept_sd": float(np.sqrt(max(cov[0, 0], 0.0))),
                   "slope_sd_per_stress_level": np.nan, "slope_sd_std_units": np.nan,
                   "intercept_slope_corr": np.nan, "baseline_coef": np.nan}
        if structure == "slope" and cov.shape[0] == 2:
            sd_std = float(np.sqrt(max(cov[1, 1], 0.0)))
            summary["slope_sd_std_units"] = sd_std
            summary["slope_sd_per_stress_level"] = sd_std / float(self.scale_[self.features.index(self.slope_feature)])
            denom = np.sqrt(max(cov[0, 0], 0.0) * max(cov[1, 1], 0.0))
            if denom > 1e-12:
                summary["intercept_slope_corr"] = float(np.clip(cov[0, 1] / denom, -1.0, 1.0))
        if "se_baseline" in self.features:
            j = self.features.index("se_baseline")
            if j in set(self.keep_.tolist()):
                pos = 1 + self.keep_.tolist().index(j)  # column 0 of the fixed design is the constant
                # Fixed effect of the personal baseline on the anchored target (SE - baseline), per SE point.
                # -1 means the prediction does not depend on the baseline at all.
                summary["baseline_coef"] = float(res.fe_params[pos] / self.scale_[j])
        self.re_summary_ = summary
        self.fit_notes_.append(
            f"{structure}: intercept SD = {summary['intercept_sd']:.3f} SE pts, "
            f"slope SD = {summary['slope_sd_per_stress_level']:.3f} SE pts per stress level, "
            f"intercept-slope corr = {summary['intercept_slope_corr']:.2f}")

    def predict(self, X: pd.DataFrame, groups=None) -> np.ndarray:
        fixed, re = self._design(X)
        pred = fixed @ self.fixed_params_
        if groups is not None and self.random_effects_:
            for i, gid in enumerate(np.asarray(groups)):
                eff = self.random_effects_.get(gid)
                if eff is not None and len(eff) == re.shape[1]:
                    pred[i] += re[i] @ eff
        return pred


def _make_estimator(kind: str, features: list[str], seed: int):
    if kind == "ridge":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0)
        )
    if kind == "mixed_effects":
        return MixedEffectsRegressor(features)
    if kind == "mixed_effects_anchored":
        # POST-HOC variant: same anchored target (SE minus the personal baseline) but the baseline is NOT
        # a fixed effect, so the random intercept cannot soak up between-person level and turn the baseline
        # coefficient into a within-person regression-to-the-mean estimate (see E6_summary.md).
        return MixedEffectsRegressor([f for f in features if f != "se_baseline"])
    if kind == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5,
                                  n_jobs=-1, random_state=seed),
        )
    if kind == "mlp":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, early_stopping=True,
                         max_iter=500, random_state=seed),
        )
    if kind in {"hgb", "hgb_monotone"}:
        return HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            l2_regularization=1.0,
            monotonic_cst=monotonic_constraints(features) if kind == "hgb_monotone" else None,
            random_state=seed,
        )
    raise ValueError(kind)


def _fit_estimator(est, X, y, sample_weight=None) -> str | None:
    """Fit ``est`` (a Pipeline or a bare estimator), passing ``sample_weight`` to the final step when
    it accepts one. Returns a note when the weights had to be skipped, else None."""
    final = est.steps[-1][1] if hasattr(est, "steps") else est
    if sample_weight is None:
        est.fit(X, y)
        return None
    if "sample_weight" not in inspect.signature(final.fit).parameters:
        est.fit(X, y)
        return f"{type(final).__name__}.fit has no sample_weight in this scikit-learn; weights skipped"
    if hasattr(est, "steps"):
        est.fit(X, y, **{f"{est.steps[-1][0]}__sample_weight": sample_weight})
    else:
        est.fit(X, y, sample_weight=sample_weight)
    return None


@dataclass
class S2SModel:
    kind: str = "hgb_monotone"
    feature_set: str = "stress_baseline"
    anchor_baseline: bool = True      # predict SE relative to the person's own baseline
    seed: int = config.RANDOM_STATE
    baseline_mode: str = "expanding"  # "expanding" | "ewm" | "shrunk": anchor AND se_baseline feature
    sample_weighting: str = "none"    # "none" | "balanced" | "poor_nights"
    poor_weight: float = 1.0          # lambda in the poor-night weights
    shrink_k: float | None = None     # pseudo-nights for the "shrunk" baseline; None -> config.SHRINK_K
    features: list[str] = field(default_factory=list)
    estimator: object = None
    train_mean: float = float("nan")
    train_stress_mean: float = float("nan")
    train_stress_sd: float = float("nan")
    cal_residuals: np.ndarray = field(default_factory=lambda: np.array([]))
    conformal_q: float = float("nan")
    weight_notes: list = field(default_factory=list)
    members: dict = field(default_factory=dict)            # ensemble: kind -> fitted S2SModel
    ensemble_weights: dict = field(default_factory=dict)   # ensemble: kind -> weight
    _oof: object = field(default=None, repr=False)         # ensemble: inner out-of-fold predictions

    # ------------------------------------------------------------------ fit
    def __post_init__(self):
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"kind must be one of {MODEL_KINDS}")
        if self.baseline_mode not in BASELINE_MODES:
            raise ValueError(f"baseline_mode must be one of {BASELINE_MODES}")
        if self.sample_weighting not in SAMPLE_WEIGHTINGS:
            raise ValueError(f"sample_weighting must be one of {SAMPLE_WEIGHTINGS}")
        self.features = list(FEATURE_SETS[self.feature_set])
        if "se_baseline" not in self.features:
            self.anchor_baseline = False

    def _spawn(self, kind: str | None = None) -> "S2SModel":
        """Unfitted copy with the same configuration (optionally another kind)."""
        return S2SModel(kind or self.kind, self.feature_set, self.anchor_baseline, self.seed,
                        self.baseline_mode, self.sample_weighting, self.poor_weight, self.shrink_k)

    def _baseline(self, df: pd.DataFrame, mode: str | None = None) -> pd.Series:
        """Personal SE baseline under ``mode``; NaN (no past nights) falls back to the training mean."""
        mode = mode or self.baseline_mode
        if mode == "ewm":
            b = df["se_baseline_ewm"]
        elif mode == "shrunk":
            n = df["se_n_past"].fillna(0.0)
            person_mean = df["se_baseline"].where(n > 0, 0.0)
            k = config.SHRINK_K if getattr(self, "shrink_k", None) is None else self.shrink_k
            b = (n * person_mean + k * self.train_mean) / (n + k)
        else:
            b = df["se_baseline"]
        return b.fillna(self.train_mean)

    def _anchor(self, df: pd.DataFrame) -> np.ndarray:
        if not self.anchor_baseline:
            return np.zeros(len(df))
        return self._baseline(df).to_numpy()

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        if "stress_dev" in self.features:
            # No stress history yet: measure today's stress against the population mean.
            dev = X["stress_dev"].fillna(X["stress"] - self.train_stress_mean)
            X = X.assign(stress_dev=dev, stress_z=X["stress_z"].fillna(dev / self.train_stress_sd))
        if "se_baseline" in self.features and (self.anchor_baseline or self.baseline_mode != "expanding"):
            # A new user has no past nights yet: give the model the population
            # baseline it is anchored to, instead of a rarely-seen missing value.
            X = X.assign(se_baseline=self._baseline(df))
        return X

    def _sample_weights(self, df: pd.DataFrame):
        if self.sample_weighting == "balanced":
            n_rows = df.groupby("participant_id")["se_next"].transform("size").to_numpy(dtype=float)
            w = 1.0 / n_rows
            return w / w.mean()  # mean 1: people with many nights do not dominate
        if self.sample_weighting == "poor_nights":
            w = 1.0 + self.poor_weight * (df["se_next"].to_numpy() < config.SE_GOOD_THRESHOLD)
            return w / w.mean()  # mean 1, so regularisation strength matches the unweighted fit
        return None

    def _fit_core(self, df: pd.DataFrame):
        self.train_mean = float(df["se_next"].mean())
        self.train_stress_mean = float(df["stress"].mean())
        within = df["stress"] - df.groupby("participant_id")["stress"].transform("mean")
        self.train_stress_sd = float(within.std()) or 1.0
        self.weight_notes = []
        if self.kind in BASELINE_KINDS:
            return self
        if self.kind == "ensemble":
            return self._fit_ensemble(df)
        y = df["se_next"].to_numpy() - self._anchor(df)
        self.estimator = _make_estimator(self.kind, self.features, self.seed)
        w = self._sample_weights(df)
        if self.kind in GROUPED_KINDS:
            if w is not None:
                self.weight_notes.append(f"{self.kind}: sample weights not applied")
            self.estimator.fit(self._X(df), y, groups=df["participant_id"].to_numpy())
        else:
            note = _fit_estimator(self.estimator, self._X(df), y, w)
            if note:
                self.weight_notes.append(note)
        return self

    def _fit_ensemble(self, df: pd.DataFrame):
        """Stacking inside one outer training fold: inner GroupKFold out-of-fold predictions of the five
        members -> non-negative weights (NNLS, normalised to sum 1) -> refit members on the whole fold."""
        groups = df["participant_id"].to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= 2:
            splitter, kw = GroupKFold(n_splits=min(5, n_groups)), {"groups": groups}
        else:
            splitter, kw = KFold(n_splits=5, shuffle=True, random_state=self.seed), {}
        y = df["se_next"].to_numpy(dtype=float)
        oof = np.full((len(df), len(ENSEMBLE_MEMBERS)), np.nan)
        for tr, te in splitter.split(df, **kw):
            for j, kind in enumerate(ENSEMBLE_MEMBERS):
                m = self._spawn(kind)._fit_core(df.iloc[tr])
                oof[te, j] = m.predict(df.iloc[te])
        w, _ = nnls(oof, y)
        w = w / w.sum() if w.sum() > 0 else np.full(len(ENSEMBLE_MEMBERS), 1.0 / len(ENSEMBLE_MEMBERS))
        self.ensemble_weights = {k: float(v) for k, v in zip(ENSEMBLE_MEMBERS, w)}
        self.members = {k: self._spawn(k)._fit_core(df) for k in ENSEMBLE_MEMBERS}
        self._oof = oof
        for m in self.members.values():
            self.weight_notes += m.weight_notes
        return self

    def fit(self, df: pd.DataFrame, calibrate: bool = True) -> "S2SModel":
        self._fit_core(df)
        if calibrate:
            self._calibrate(df)
        return self

    def _calibrate(self, df: pd.DataFrame):
        """Cross-conformal: out-of-fold residuals over held-out participants."""
        if self.kind == "ensemble" and self._oof is not None:
            # Reuse the inner out-of-fold member predictions (already held-out by participant) instead
            # of refitting the whole stack five more times. The weights were fitted on these same
            # predictions (5 parameters), so the residuals are very slightly optimistic.
            w = np.array([self.ensemble_weights[k] for k in ENSEMBLE_MEMBERS])
            res = df["se_next"].to_numpy() - np.clip(self._oof @ w, 0.0, 100.0)
        else:
            groups = df["participant_id"].to_numpy()
            n_groups = len(np.unique(groups))
            if n_groups >= 3:
                splitter, kw = GroupKFold(n_splits=min(5, n_groups)), {"groups": groups}
            else:
                splitter, kw = KFold(n_splits=5, shuffle=True, random_state=self.seed), {}
            res = np.full(len(df), np.nan)
            for tr, te in splitter.split(df, **kw):
                m = self._spawn()._fit_core(df.iloc[tr])
                res[te] = df["se_next"].to_numpy()[te] - m.predict(df.iloc[te])
        self.cal_residuals = res[~np.isnan(res)]
        n = len(self.cal_residuals)
        level = min(1.0, np.ceil((n + 1) * (1 - config.CONFORMAL_ALPHA)) / max(n, 1))
        self.conformal_q = float(np.quantile(np.abs(self.cal_residuals), level)) if n else float("nan")

    # -------------------------------------------------------------- predict
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "population_mean":
            return np.full(len(df), self.train_mean)
        if self.kind == "personal_baseline":
            return df["se_baseline"].fillna(self.train_mean).to_numpy()
        if self.kind == "personal_baseline_ewm":
            return self._baseline(df, "ewm").to_numpy()
        if self.kind == "personal_baseline_shrunk":
            return self._baseline(df, "shrunk").to_numpy()
        if self.kind == "last_night":
            return df["se_prev"].fillna(df["se_baseline"]).fillna(self.train_mean).to_numpy()
        if self.kind == "ensemble":
            return np.clip(sum(self.ensemble_weights[k] * m.predict(df) for k, m in self.members.items()),
                           0.0, 100.0)
        if self.kind in GROUPED_KINDS:
            raw = self.estimator.predict(self._X(df), groups=df["participant_id"].to_numpy())
        else:
            raw = self.estimator.predict(self._X(df))
        pred = self._anchor(df) + raw
        return np.clip(pred, 0.0, 100.0)

    def predict_interval(self, df: pd.DataFrame):
        p = self.predict(df)
        return p, np.clip(p - self.conformal_q, 0, 100), np.clip(p + self.conformal_q, 0, 100)

    def prob_poor(self, df: pd.DataFrame, threshold: float = config.SE_GOOD_THRESHOLD) -> np.ndarray:
        """P(SE < threshold) from the empirical out-of-fold residual distribution."""
        p = self.predict(df)
        r = self.cal_residuals
        if len(r) == 0:
            return np.full(len(p), np.nan)
        return ((p[:, None] + r[None, :]) < threshold).mean(axis=1)

    def what_if(self, df: pd.DataFrame, levels=STRESS_LEVELS) -> np.ndarray:
        """Predicted SE for each row if TODAY's stress were each level (rows x levels)."""
        return np.column_stack([self.predict(apply_today_stress(df, lv)) for lv in levels])

    def summary(self) -> dict:
        extra = {}
        if self.kind in GROUPED_KINDS and self.estimator is not None:
            extra = {"mixed_re_structure": self.estimator.re_structure_,
                     "mixed_re_summary": self.estimator.re_summary_,
                     "mixed_fit_notes": self.estimator.fit_notes_}
        if self.kind == "ensemble":
            extra = {"ensemble_weights": dict(self.ensemble_weights)}
            if "mixed_effects" in self.members:
                mixed = self.members["mixed_effects"].estimator
                extra["mixed_re_structure"] = mixed.re_structure_
                extra["mixed_re_summary"] = mixed.re_summary_
        return {
            **extra,
            "kind": self.kind,
            "feature_set": self.feature_set,
            "anchor_baseline": self.anchor_baseline,
            "baseline_mode": self.baseline_mode,
            "sample_weighting": self.sample_weighting,
            "poor_weight": self.poor_weight,
            "shrink_k": getattr(self, "shrink_k", None),
            "weight_notes": list(getattr(self, "weight_notes", [])),  # old pickles lack the field
            "features": self.features,
            "train_mean_se": round(self.train_mean, 3),
            "conformal_q90": None if np.isnan(self.conformal_q) else round(self.conformal_q, 3),
            "n_calibration_residuals": int(len(self.cal_residuals)),
        }
