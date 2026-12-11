# %% [markdown]
# # 08_bob_patient_feats: patient-level features on top of tabular_pipeline
#
# Adds disease_duration, per-patient off/on aggregates, visit-rank features,
# lag/lead off/on, and per-patient off-vs-age slope to the feature set.
# Same GroupKFold(5) cv on patient_id as experiment 05.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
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


# Apply feature engineering (no target in input); realign y by pandas index
visits_fe = add_features(visits.drop(columns=["target"]))
y = visits.loc[visits_fe.index, "target"]  # realign after sort_values
X_full = visits_fe.drop(columns=["Index", "patient_id"])

# Patient-grouped CV splits
cv_splits = list(
    GroupKFold(n_splits=5).split(X_full, y, groups=visits_fe["patient_id"])
)

# Evaluate
model = tabular_pipeline("regressor")
report = evaluate(model, X_full, y, splitter=cv_splits)

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("08_bob_patient_feats", report)

# Print RMSE mean ± std and comparison
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"08_bob_patient_feats  RMSE: {mean:.4f} ± {std:.4f}")
print(f"05_bob_tabular        RMSE: 7.5300 ± 0.1300  (reference)")
delta = mean - 7.53
sign = "▲ worse" if delta > 0 else "▼ better"
print(f"Delta vs 05: {delta:+.4f}  ({sign})")

# Top-10 permutation importances
perm = report.inspection.permutation_importance(
    data_source="test", n_repeats=5, max_samples=0.5, seed=0
)
top10 = (
    perm.frame()
    .query("metric == 'r2'")
    .sort_values("value_mean", ascending=False)
    .head(10)[["feature", "value_mean", "value_std"]]
    .reset_index(drop=True)
)
print("\nTop-10 permutation importances (r2 decrease, mean across folds):")
print(top10.to_string(index=False))

# (The URL is printed by project.put above.)
