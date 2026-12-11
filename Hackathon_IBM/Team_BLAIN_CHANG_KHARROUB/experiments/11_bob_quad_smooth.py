# %% [markdown]
# # 11_bob_quad_smooth: smoothed predictions + quadratic s1 features
#
# Two variants on top of TwoStagePatientModel (exp 10):
#
# A) 11a_bob_smooth: same model, predictions smoothed per patient via polyfit
#    (deg=2 if ≥4 visits, deg=1 if 2-3 visits, no-op for 1 visit).
# B) 11b_bob_quad: A + s1_quad_at_age and off_best_quad_at_age features in
#    _build_s1_features, and both stages use a tuned HGBR
#    (max_iter=500, learning_rate=0.05).

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login
from skrub import TableVectorizer, tabular_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Credentials
skore_cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ.setdefault("SKORE_HUB_API_KEY", skore_cfg["api_key"])
os.environ.setdefault("SKORE_HUB_URI", skore_cfg["hub_url"])

login(mode="hub")

# Data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")

visits = X_train_raw.merge(y_train_raw, on="Index")


# Training-data statistics
def compute_train_stats(df: pd.DataFrame) -> dict:
    """Compute rater bias and global off/on ratio from X only (no target)."""
    pat_off_mean = df.groupby("patient_id")["off"].transform("mean")
    pat_on_mean  = df.groupby("patient_id")["on"].transform("mean")
    off_dev = df["off"] - pat_off_mean
    on_dev  = df["on"]  - pat_on_mean
    rater_off_bias = df.assign(_d=off_dev).groupby("rater_id")["_d"].mean()
    rater_on_bias  = df.assign(_d=on_dev ).groupby("rater_id")["_d"].mean()
    mask = df["off"].notna() & df["on"].notna() & (df["on"] != 0)
    global_ratio = float((df.loc[mask, "off"] / df.loc[mask, "on"]).median())
    return {
        "rater_off_bias": rater_off_bias,
        "rater_on_bias":  rater_on_bias,
        "global_off_on_ratio": global_ratio,
    }


# Feature engineering
def add_features(
    df: pd.DataFrame,
    rater_off_bias: pd.Series,
    rater_on_bias: pd.Series,
    global_off_on_ratio: float,
) -> pd.DataFrame:
    """Add all patient-level engineered features (no target needed or used).

    Sorts within each patient by age; pandas index is preserved.
    Input must contain patient_id (kept); caller drops it before model.
    """
    df = df.copy()

    df["off_missing"] = df["off"].isna().astype(int)
    df["on_missing"]  = df["on"].isna().astype(int)
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]

    for col in ("off", "on"):
        grp = df.groupby("patient_id")[col]
        df[f"{col}_pat_mean"]   = grp.transform("mean")
        df[f"{col}_pat_median"] = grp.transform("median")
        df[f"{col}_pat_std"]    = grp.transform("std")
        df[f"{col}_pat_count"]  = grp.transform("count")

    df = df.sort_values(["patient_id", "age"]).copy()
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["years_since_first_visit"] = (
        df["age"] - df.groupby("patient_id")["age"].transform("min")
    )

    for col in ("off", "on"):
        df[f"prev_{col}"] = df.groupby("patient_id")[col].shift(1)
        df[f"next_{col}"] = df.groupby("patient_id")[col].shift(-1)

    def _slope(sub: pd.DataFrame) -> float:
        mask = sub["off"].notna()
        if mask.sum() < 2:
            return np.nan
        return float(np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off"], 1)[0])

    slope_map = df.groupby("patient_id").apply(_slope)
    df["off_age_slope"] = df["patient_id"].map(slope_map)

    def _trend_map(sub: pd.DataFrame, col: str) -> pd.Series:
        mask = sub[col].notna()
        if mask.sum() < 2:
            return pd.Series(np.nan, index=sub.index)
        coef = np.polyfit(sub.loc[mask, "age"], sub.loc[mask, col], 1)
        return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

    for col, feat in (("off", "off_trend_at_age"), ("on", "on_trend_at_age")):
        trend = df.groupby("patient_id", group_keys=False).apply(
            lambda sub, c=col: _trend_map(sub, c)
        )
        df[feat] = trend

    df["rater_off_bias"] = df["rater_id"].map(rater_off_bias).fillna(0.0)
    df["rater_on_bias"]  = df["rater_id"].map(rater_on_bias).fillna(0.0)
    df["off_rater_corrected"] = df["off"] - df["rater_off_bias"]
    df["on_rater_corrected"]  = df["on"]  - df["rater_on_bias"]

    def _ratio(sub: pd.DataFrame) -> float:
        mask = sub["off"].notna() & sub["on"].notna() & (sub["on"] != 0)
        if mask.sum() == 0:
            return np.nan
        return float((sub.loc[mask, "off"] / sub.loc[mask, "on"]).median())

    ratio_map = df.groupby("patient_id").apply(_ratio)
    pat_ratio = df["patient_id"].map(ratio_map).fillna(global_off_on_ratio)
    df["off_from_on"] = df["on"] * pat_ratio
    df["off_best"] = df["off"].where(df["off"].notna(), df["off_from_on"])

    return df


# Stage-1 feature columns
S1_COLS = [
    "on", "off", "time_since_intake_on", "time_since_intake_off", "ledd",
    "age", "age_at_diagnosis", "disease_duration", "sexM",
    "off_rater_corrected", "on_rater_corrected", "off_missing", "on_missing",
]


def _poly_deg(n: int) -> int | None:
    """Return polynomial degree for n visits: 2 if ≥4, 1 if 2-3, None if 1."""
    if n >= 4:
        return 2
    if n >= 2:
        return 1
    return None


def _build_s1_features(
    df_pid_age: pd.DataFrame,
    s1_preds: np.ndarray,
    add_quad: bool = False,
) -> pd.DataFrame:
    """Build patient-level s1 features, robust to any input row order.

    Sorts internally by (patient_id, age), computes features, reindexes back.
    If add_quad=True, also adds s1_quad_at_age and off_best_quad_at_age.
    """
    orig_index = df_pid_age.index
    df = df_pid_age.copy()
    df["_s1"] = s1_preds
    df = df.sort_values(["patient_id", "age"])

    df["s1_pat_mean"]       = df.groupby("patient_id")["_s1"].transform("mean")
    df["s1_pat_median"]     = df.groupby("patient_id")["_s1"].transform("median")
    df["prev_s1"]           = df.groupby("patient_id")["_s1"].shift(1)
    df["next_s1"]           = df.groupby("patient_id")["_s1"].shift(-1)
    df["s1_minus_pat_mean"] = df["_s1"] - df["s1_pat_mean"]

    def _trend(sub: pd.DataFrame) -> pd.Series:
        if len(sub) < 2:
            return pd.Series(np.nan, index=sub.index)
        coef = np.polyfit(sub["age"], sub["_s1"], 1)
        return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

    df["s1_trend_at_age"] = df.groupby("patient_id", group_keys=False).apply(_trend)

    if add_quad:
        def _quad_s1(sub: pd.DataFrame) -> pd.Series:
            deg = _poly_deg(len(sub))
            if deg is None:
                return pd.Series(np.nan, index=sub.index)
            coef = np.polyfit(sub["age"], sub["_s1"], deg)
            return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

        df["s1_quad_at_age"] = df.groupby("patient_id", group_keys=False).apply(_quad_s1)

        def _quad_off_best(sub: pd.DataFrame) -> pd.Series:
            mask = sub["off_best"].notna()
            n = mask.sum()
            deg = _poly_deg(n)
            if deg is None:
                return pd.Series(np.nan, index=sub.index)
            coef = np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off_best"], deg)
            return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

        df["off_best_quad_at_age"] = df.groupby("patient_id", group_keys=False).apply(_quad_off_best)

    feat_cols = ["s1_pat_mean", "s1_pat_median", "prev_s1", "next_s1",
                 "s1_minus_pat_mean", "s1_trend_at_age"]
    if add_quad:
        feat_cols += ["s1_quad_at_age", "off_best_quad_at_age"]

    return df[feat_cols].reindex(orig_index)


def _smooth_predictions(
    pred: np.ndarray,
    df_pid_age: pd.DataFrame,
) -> np.ndarray:
    """Smooth predictions per patient using polyfit (deg=2 if ≥4 visits,
    deg=1 if 2-3 visits, no-op for 1 visit). Returns predictions in the
    original input row order."""
    orig_index = df_pid_age.index
    df = df_pid_age.copy()
    df["_pred"] = pred
    df = df.sort_values(["patient_id", "age"])

    def _smooth(sub: pd.DataFrame) -> pd.Series:
        deg = _poly_deg(len(sub))
        if deg is None:
            return sub["_pred"]
        coef = np.polyfit(sub["age"], sub["_pred"], deg)
        return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

    smoothed = df.groupby("patient_id", group_keys=False).apply(_smooth)
    df["_pred_smooth"] = smoothed
    return df["_pred_smooth"].reindex(orig_index).values


# Variant A: smoothed predictions
class SmoothedTwoStage(BaseEstimator, RegressorMixin):
    """TwoStagePatientModel + per-patient polynomial smoothing of predictions.

    X must keep patient_id and age; drop Index before passing.
    """

    def __init__(self, add_quad: bool = False, use_tuned_hgbr: bool = False) -> None:
        self.add_quad = add_quad
        self.use_tuned_hgbr = use_tuned_hgbr

    def _make_stage1(self) -> HistGradientBoostingRegressor:
        if self.use_tuned_hgbr:
            return HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.05, random_state=0
            )
        return HistGradientBoostingRegressor(random_state=0)

    def _make_stage2(self):
        if self.use_tuned_hgbr:
            return make_pipeline(
                TableVectorizer(),
                HistGradientBoostingRegressor(
                    max_iter=500, learning_rate=0.05, random_state=0
                ),
            )
        return tabular_pipeline("regressor")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SmoothedTwoStage":
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        s1_cols = [c for c in S1_COLS if c in X.columns]
        self.stage1_ = self._make_stage1()
        self.stage1_.fit(X[s1_cols], y)

        oof_s1 = np.full(len(X), np.nan)
        for tr_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups=X["patient_id"]):
            m = clone(self.stage1_)
            m.fit(X.iloc[tr_idx][s1_cols], y.iloc[tr_idx])
            oof_s1[val_idx] = m.predict(X.iloc[val_idx][s1_cols])

        # off_best is needed for off_best_quad_at_age; pass it alongside pid/age
        pid_age = X[["patient_id", "age"]].copy()
        if self.add_quad and "off_best" in X.columns:
            pid_age = X[["patient_id", "age", "off_best"]].copy()

        s1_feats = _build_s1_features(pid_age, oof_s1, add_quad=self.add_quad)
        X2 = X.drop(columns=["patient_id"]).join(s1_feats)
        self.stage2_ = self._make_stage2()
        self.stage2_.fit(X2, y)
        self.s1_cols_ = s1_cols
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        orig_order = X.index
        X = X.reset_index(drop=True)

        s1 = self.stage1_.predict(X[self.s1_cols_])

        pid_age = X[["patient_id", "age"]].copy()
        if self.add_quad and "off_best" in X.columns:
            pid_age = X[["patient_id", "age", "off_best"]].copy()

        s1f = _build_s1_features(pid_age, s1, add_quad=self.add_quad)
        raw_pred = self.stage2_.predict(X.drop(columns=["patient_id"]).join(s1f))

        # Smooth per patient (sort internally, return in reset-index order)
        smoothed = _smooth_predictions(raw_pred, X[["patient_id", "age"]])
        return smoothed


# Build X_full / y
train_stats = compute_train_stats(visits.drop(columns=["target"]))
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]
X_full = visits_fe.drop(columns=["Index"])   # keep patient_id and age

# Patient-grouped CV splits
cv_splits = list(
    GroupKFold(n_splits=5).split(X_full, y, groups=X_full["patient_id"])
)

project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)

# Variant A
report_a = evaluate(SmoothedTwoStage(add_quad=False, use_tuned_hgbr=False),
                    X_full, y, splitter=cv_splits)
project.put("11a_bob_smooth", report_a)

rmse_a_df = report_a.metrics.get("rmse")
mean_a = rmse_a_df.xs("mean", axis=1, level=1).iloc[0, 0]
std_a  = rmse_a_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"11a_bob_smooth  RMSE: {mean_a:.4f} ± {std_a:.4f}")

# Variant B
report_b = evaluate(SmoothedTwoStage(add_quad=True, use_tuned_hgbr=True),
                    X_full, y, splitter=cv_splits)
project.put("11b_bob_quad", report_b)

rmse_b_df = report_b.metrics.get("rmse")
mean_b = rmse_b_df.xs("mean", axis=1, level=1).iloc[0, 0]
std_b  = rmse_b_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"11b_bob_quad    RMSE: {mean_b:.4f} ± {std_b:.4f}")

# Summary
print(f"10_bob_two_stage RMSE: 3.9900 ± 0.0700  (reference)")
best_mean = min(mean_a, mean_b)
best_name = "11a" if mean_a <= mean_b else "11b"
delta = best_mean - 3.99
sign = "▲ worse" if delta > 0 else "▼ better"
print(f"Best: {best_name}  RMSE {best_mean:.4f}  delta vs 10: {delta:+.4f}  ({sign})")
