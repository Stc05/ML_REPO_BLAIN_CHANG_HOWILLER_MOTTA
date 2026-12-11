# %% [markdown]
# # 10_bob_two_stage: two-stage patient model
#
# Stage 1: HistGradientBoostingRegressor on visit-level columns.
# Out-of-fold (inner GroupKFold(5) on patient_id) predictions feed patient-level
# s1 features (mean, median, trend, lag/lead, deviation) into Stage 2:
# tabular_pipeline("regressor") on the full add_features feature set + s1 features.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import Project, evaluate, login
from skrub import tabular_pipeline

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


def _build_s1_features(df_pid_age: pd.DataFrame, s1_preds: np.ndarray) -> pd.DataFrame:
    """Build patient-level s1 features, robust to any input row order.

    Internally sorts by (patient_id, age) so lag/lead and trend are correct,
    then reindexes the result back to the original row order.
    """
    orig_index = df_pid_age.index
    df = df_pid_age.copy()
    df["_s1"] = s1_preds
    df = df.sort_values(["patient_id", "age"])  # sort for correct lag/lead/trend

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

    feat_cols = ["s1_pat_mean", "s1_pat_median", "prev_s1", "next_s1",
                 "s1_minus_pat_mean", "s1_trend_at_age"]
    return df[feat_cols].reindex(orig_index)


# Two-stage estimator
class TwoStagePatientModel(BaseEstimator, RegressorMixin):
    """Two-stage model: visit-level HGBR -> patient-level tabular_pipeline.

    X must keep patient_id and age; drop Index before passing.
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TwoStagePatientModel":
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        # Stage 1: fit on visit-level columns
        s1_cols_present = [c for c in S1_COLS if c in X.columns]
        self.stage1_ = HistGradientBoostingRegressor(random_state=0)
        self.stage1_.fit(X[s1_cols_present], y)

        # Out-of-fold stage-1 predictions (inner GroupKFold on patient_id)
        oof_s1 = np.full(len(X), np.nan)
        inner_cv = GroupKFold(n_splits=5)
        for tr_idx, val_idx in inner_cv.split(X, y, groups=X["patient_id"]):
            m = clone(self.stage1_)
            m.fit(X.iloc[tr_idx][s1_cols_present], y.iloc[tr_idx])
            oof_s1[val_idx] = m.predict(X.iloc[val_idx][s1_cols_present])

        # Build s1 features (_build_s1_features sorts by patient/age itself)
        s1_feats = _build_s1_features(X[["patient_id", "age"]], oof_s1)

        # Stage 2: all add_features columns (patient_id already dropped) + s1 feats
        X2 = X.drop(columns=["patient_id"]).join(s1_feats)
        self.stage2_ = tabular_pipeline("regressor")
        self.stage2_.fit(X2, y)

        self.s1_cols_present_ = s1_cols_present
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        orig_index = X.index
        X = X.reset_index(drop=True)

        s1_preds = self.stage1_.predict(X[self.s1_cols_present_])
        s1_feats = _build_s1_features(X[["patient_id", "age"]], s1_preds)
        X2 = X.drop(columns=["patient_id"]).join(s1_feats)
        return self.stage2_.predict(X2)


# Build X_full / y
train_stats = compute_train_stats(visits.drop(columns=["target"]))
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]
# Keep patient_id and age; drop Index only
X_full = visits_fe.drop(columns=["Index"])

# Patient-grouped CV splits
cv_splits = list(
    GroupKFold(n_splits=5).split(X_full, y, groups=X_full["patient_id"])
)

# Evaluate
report = evaluate(TwoStagePatientModel(), X_full, y, splitter=cv_splits)

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("10_bob_two_stage", report)

# Print RMSE mean ± std and comparison
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"10_bob_two_stage    RMSE: {mean:.4f} ± {std:.4f}")
print(f"09_bob_trend_rater  RMSE: 4.3400 ± 0.0500  (reference)")
delta = mean - 4.34
sign = "▲ worse" if delta > 0 else "▼ better"
print(f"Delta vs 09: {delta:+.4f}  ({sign})")

# RMSE on visits where off is missing vs present
# get_predictions returns list[array], one per fold; stitch via split_indices
X_arr = X_full.reset_index(drop=True)
y_arr = y.reset_index(drop=True).values
preds_list = report.get_predictions(data_source="test")
all_pred = np.full(len(X_arr), np.nan)
for fold_preds, (_, test_idx) in zip(preds_list, report.split_indices):
    all_pred[test_idx] = fold_preds

off_missing_flag = X_arr["off_missing"].values
has_pred = ~np.isnan(all_pred)
mask_miss = (off_missing_flag == 1) & has_pred
mask_pres = (off_missing_flag == 0) & has_pred
rmse_missing = float(np.sqrt(np.mean((all_pred[mask_miss] - y_arr[mask_miss]) ** 2)))
rmse_present = float(np.sqrt(np.mean((all_pred[mask_pres] - y_arr[mask_pres]) ** 2)))
print(f"\nRMSE where off missing:  {rmse_missing:.4f}  (n={int(mask_miss.sum())})")
print(f"RMSE where off present:  {rmse_present:.4f}  (n={int(mask_pres.sum())})")
