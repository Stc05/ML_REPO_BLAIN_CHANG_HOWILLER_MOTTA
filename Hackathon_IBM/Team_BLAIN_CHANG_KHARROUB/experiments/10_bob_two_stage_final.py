# %% [markdown]
# # 10_bob_two_stage_final: train-all + submission for two-stage model
#
# 1. Patient-grouped holdout (GroupShuffleSplit, 20 % of patients as test)
#    -> EstimatorReport; put as '10_bob_two_stage_final'.
# 2. Retrains on all labelled data, predicts X_test, writes submission.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from skore import EstimatorReport, Project, login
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
X_test_raw  = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")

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

        s1_cols = [c for c in S1_COLS if c in X.columns]
        self.stage1_ = HistGradientBoostingRegressor(random_state=0)
        self.stage1_.fit(X[s1_cols], y)

        oof_s1 = np.full(len(X), np.nan)
        for tr_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups=X["patient_id"]):
            m = clone(self.stage1_)
            m.fit(X.iloc[tr_idx][s1_cols], y.iloc[tr_idx])
            oof_s1[val_idx] = m.predict(X.iloc[val_idx][s1_cols])

        s1_feats = _build_s1_features(X[["patient_id", "age"]], oof_s1)
        X2 = X.drop(columns=["patient_id"]).join(s1_feats)
        self.stage2_ = tabular_pipeline("regressor")
        self.stage2_.fit(X2, y)
        self.s1_cols_ = s1_cols
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)
        s1 = self.stage1_.predict(X[self.s1_cols_])
        s1f = _build_s1_features(X[["patient_id", "age"]], s1)
        return self.stage2_.predict(X.drop(columns=["patient_id"]).join(s1f))


# 1. Build X_full / y for training
train_stats = compute_train_stats(visits.drop(columns=["target"]))
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]   # realign after sort_values
X_full = visits_fe.drop(columns=["Index"])  # keep patient_id and age

# 2. Patient-grouped holdout (20 % of patients) -> EstimatorReport
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X_full, y, groups=X_full["patient_id"]))

X_tr = X_full.iloc[train_idx]
y_tr = y.iloc[train_idx]
X_te = X_full.iloc[test_idx]
y_te = y.iloc[test_idx]

report = EstimatorReport(
    TwoStagePatientModel(),   # unfitted, EstimatorReport fits it internally
    X_train=X_tr,
    y_train=y_tr,
    X_test=X_te,
    y_test=y_te,
)
model = report.estimator_    # fitted instance for cloning below

project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("10_bob_two_stage_final", report)

rmse_val = report.metrics.get("rmse")
if hasattr(rmse_val, "iloc"):
    rmse_val = rmse_val.iloc[0, 0]
print(f"Grouped-holdout RMSE (20% patients): {float(rmse_val):.4f}")

# 3. Retrain on all training data
final = clone(model).fit(X_full, y)

# 4. Apply add_features to test patients, predict, restore Index order
test_fe = add_features(X_test_raw, **train_stats)   # test patients only
test_index_col = test_fe["Index"].copy()
X_test_features = test_fe.drop(columns=["Index"])   # keep patient_id for s1 features

preds = final.predict(X_test_features)

pred_df = pd.DataFrame({"Index": test_index_col.values, "target": preds})
pred_df = pred_df.sort_values("Index").reset_index(drop=True)

# 5. Write submission and run checks
out_path = PROJECT_ROOT / "submissions" / "10_bob_two_stage_final.csv"
out_path.parent.mkdir(exist_ok=True)
pred_df.to_csv(out_path, index=False)

n_rows   = len(pred_df)
n_nan    = int(pred_df["target"].isna().sum())
sample   = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
order_ok = (pred_df["Index"].values == sample["Index"].values).all()

print(f"Rows:      {n_rows}  (expected 11013)")
print(f"NaN preds: {n_nan}   (expected 0)")
print(f"Index order matches sample_submission: {order_ok}")
