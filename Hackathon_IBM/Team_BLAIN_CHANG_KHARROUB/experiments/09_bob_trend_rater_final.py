# %% [markdown]
# # 09_bob_trend_rater_final: train-all + submission for trend/rater model
#
# 1. Evaluates the model with a 0.2 holdout split (EstimatorReport).
# 2. Retrains on all labelled data, applies add_features to X_test
#    (test patients only), restores Index order, writes
#    submissions/09_bob_trend_rater_final.csv.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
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
    """
    df = df.copy()

    # 0. Missingness flags
    df["off_missing"] = df["off"].isna().astype(int)
    df["on_missing"]  = df["on"].isna().astype(int)

    # 1. Disease duration
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]

    # 2. Per-patient off/on aggregates
    for col in ("off", "on"):
        grp = df.groupby("patient_id")[col]
        df[f"{col}_pat_mean"]   = grp.transform("mean")
        df[f"{col}_pat_median"] = grp.transform("median")
        df[f"{col}_pat_std"]    = grp.transform("std")
        df[f"{col}_pat_count"]  = grp.transform("count")

    # 3. Sort within patient by age
    df = df.sort_values(["patient_id", "age"]).copy()
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["years_since_first_visit"] = (
        df["age"] - df.groupby("patient_id")["age"].transform("min")
    )

    # 4. Lag / lead off and on
    for col in ("off", "on"):
        df[f"prev_{col}"] = df.groupby("patient_id")[col].shift(1)
        df[f"next_{col}"] = df.groupby("patient_id")[col].shift(-1)

    # 5. Per-patient slope of off vs age
    def _slope(sub: pd.DataFrame) -> float:
        mask = sub["off"].notna()
        if mask.sum() < 2:
            return np.nan
        return float(np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off"], 1)[0])

    slope_map = df.groupby("patient_id").apply(_slope)
    df["off_age_slope"] = df["patient_id"].map(slope_map)

    # 6. Per-patient trend: predicted off/on at each visit age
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

    # 7. Rater bias correction (uses train-derived bias, 0 for unseen raters)
    df["rater_off_bias"] = df["rater_id"].map(rater_off_bias).fillna(0.0)
    df["rater_on_bias"]  = df["rater_id"].map(rater_on_bias).fillna(0.0)
    df["off_rater_corrected"] = df["off"] - df["rater_off_bias"]
    df["on_rater_corrected"]  = df["on"]  - df["rater_on_bias"]

    # 8. off estimated from on via per-patient ratio (fallback: global median)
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


# 1. Build X_full / y for training
train_stats = compute_train_stats(visits.drop(columns=["target"]))
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]   # realign after sort_values
X_full = visits_fe.drop(columns=["Index", "patient_id"])

# 2. Evaluate with 0.2 holdout -> EstimatorReport
model = tabular_pipeline("regressor")
report = evaluate(model, X_full, y, splitter=0.2)

project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("09_bob_trend_rater_final", report)

rmse_val = report.metrics.get("rmse")
if hasattr(rmse_val, "iloc"):
    rmse_val = rmse_val.iloc[0, 0]
print(f"Holdout RMSE (0.2): {float(rmse_val):.4f}")

# 3. Retrain on all training data
final = clone(model).fit(X_full, y)

# 4. Apply add_features to test patients, predict, restore Index order
# Train stats (rater bias, global ratio) come from the full training set.
test_fe = add_features(X_test_raw, **train_stats)
test_index_col = test_fe["Index"].copy()
X_test_features = test_fe.drop(columns=["Index", "patient_id"])

preds = final.predict(X_test_features)

# Restore original X_test order (sort by Index to match sample_submission)
pred_df = pd.DataFrame({"Index": test_index_col.values, "target": preds})
pred_df = pred_df.sort_values("Index").reset_index(drop=True)

# 5. Write submission and run checks
out_path = PROJECT_ROOT / "submissions" / "09_bob_trend_rater_final.csv"
out_path.parent.mkdir(exist_ok=True)
pred_df.to_csv(out_path, index=False)

n_rows   = len(pred_df)
n_nan    = int(pred_df["target"].isna().sum())
sample   = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
order_ok = (pred_df["Index"].values == sample["Index"].values).all()

print(f"Rows:      {n_rows}  (expected 11013)")
print(f"NaN preds: {n_nan}   (expected 0)")
print(f"Index order matches sample_submission: {order_ok}")
