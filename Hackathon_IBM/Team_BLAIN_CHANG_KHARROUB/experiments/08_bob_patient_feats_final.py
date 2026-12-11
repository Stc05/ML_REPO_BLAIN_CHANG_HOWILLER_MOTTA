# %% [markdown]
# # 08_bob_patient_feats_final: train-all + submission for patient-feat model
#
# 1. Evaluates tabular_pipeline("regressor") with a 0.2 holdout split.
# 2. Retrains on all labelled data, predicts on X_test, writes submission.
# Uses the same add_features() as 08_bob_patient_feats (applied
# separately to train and test patients).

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


# Feature engineering (uses only X columns, no target)
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add patient-level engineered features to a visits dataframe.

    Input contains all raw X columns (including patient_id, age,
    age_at_diagnosis, on, off) but NOT target.  Sorts rows within each
    patient by age; the pandas index is preserved so callers can realign
    target via ``visits.loc[result.index, "target"]``.
    """
    df = df.copy()

    # 1. disease duration
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]

    # 2. per-patient off/on aggregates
    for col in ("off", "on"):
        grp = df.groupby("patient_id")[col]
        df[f"{col}_pat_mean"]   = grp.transform("mean")
        df[f"{col}_pat_median"] = grp.transform("median")
        df[f"{col}_pat_std"]    = grp.transform("std")
        df[f"{col}_pat_count"]  = grp.transform("count")

    # 3. sort within patient by age (pandas index preserved -> y still alignable)
    df = df.sort_values(["patient_id", "age"]).copy()
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["years_since_first_visit"] = df["age"] - df.groupby("patient_id")["age"].transform("min")

    # 4. previous / next off and on (lag/lead within patient)
    for col in ("off", "on"):
        df[f"prev_{col}"] = df.groupby("patient_id")[col].shift(1)
        df[f"next_{col}"] = df.groupby("patient_id")[col].shift(-1)

    # 5. per-patient slope of off vs age (NaN if < 2 non-missing off values)
    def _slope(sub: pd.DataFrame) -> float:
        mask = sub["off"].notna()
        if mask.sum() < 2:
            return np.nan
        return float(np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off"], 1)[0])

    slope_map = df.groupby("patient_id").apply(_slope)
    df["off_age_slope"] = df["patient_id"].map(slope_map)

    return df


# 1. Build X_full / y for training
visits_fe = add_features(visits.drop(columns=["target"]))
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
project.put("08_bob_patient_final", report)

# Print holdout RMSE (EstimatorReport returns a scalar)
rmse_val = report.metrics.get("rmse")
if hasattr(rmse_val, "iloc"):
    rmse_val = rmse_val.iloc[0, 0]
print(f"Holdout RMSE (0.2): {float(rmse_val):.4f}")

# 3. Retrain on all training data
final = clone(model).fit(X_full, y)

# 4. Apply add_features to test patients, predict, restore original order
test_fe = add_features(X_test_raw)          # test patients have their own visits
# test_fe is sorted by [patient_id, age]; keep original Index for reordering
test_index_col = test_fe["Index"].copy()
X_test_features = test_fe.drop(columns=["Index", "patient_id"])

preds = final.predict(X_test_features)

# Restore original X_test row order (sort by Index to match sample_submission)
pred_df = pd.DataFrame({"Index": test_index_col.values, "target": preds})
pred_df = pred_df.sort_values("Index").reset_index(drop=True)

# 5. Write submission
out_path = PROJECT_ROOT / "submissions" / "08_bob_patient_final.csv"
out_path.parent.mkdir(exist_ok=True)
pred_df.to_csv(out_path, index=False)

# Checks
n_rows   = len(pred_df)
n_nan    = int(pred_df["target"].isna().sum())
sample   = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
order_ok = (pred_df["Index"].values == sample["Index"].values).all()

print(f"Rows:      {n_rows}  (expected 11013)")
print(f"NaN preds: {n_nan}   (expected 0)")
print(f"Index order matches sample_submission: {order_ok}")
