# %% [markdown]
# # 04_bob_hgbr: HistGradientBoostingRegressor, NaNs kept
#
# DAY2 step 4: tree-based boosting that handles missing values natively.
# Same X (8 numeric features), y, and GroupKFold(5) cv_splits as 03.
# No imputation, missingness is signal, not noise.

# %%
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from skore import Project, evaluate, login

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
y = visits["target"]

FEATURE_COLS = [
    "sexM",
    "age_at_diagnosis",
    "age",
    "ledd",
    "time_since_intake_on",
    "time_since_intake_off",
    "on",
    "off",
]
X = visits[FEATURE_COLS]

# Patient-grouped CV splits
cv_splits = list(GroupKFold(n_splits=5).split(X, y, groups=visits["patient_id"]))

# Evaluate
hgbr = HistGradientBoostingRegressor(random_state=0)
report = evaluate(hgbr, X, y, splitter=cv_splits)

# Print RMSE mean ± std
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"hgbr  RMSE: {mean:.4f} ± {std:.4f}")

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("04_bob_hgbr", report)
