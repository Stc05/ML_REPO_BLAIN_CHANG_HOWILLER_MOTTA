# %% [markdown]
# # 03_bob_grouped_cv: Patient-grouped 5-fold CV
#
# DAY2 step 3: GroupKFold(n_splits=5) on patient_id.
# Evaluates dummy and ridge separately (ComparisonReport can't be put).
# Reports pushed as '03_bob_cv_dummy' and '03_bob_cv_ridge'.

# %%
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Credentials
skore_cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ.setdefault("SKORE_HUB_API_KEY", skore_cfg["api_key"])
os.environ.setdefault("SKORE_HUB_URI", skore_cfg["hub_url"])

login(mode="hub")

# Data (same as 02_bob_ridge)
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
dummy = DummyRegressor(strategy="mean")
ridge = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=0.1))

dummy_report = evaluate(dummy, X, y, splitter=cv_splits)
ridge_report = evaluate(ridge, X, y, splitter=cv_splits)

# Print RMSE mean ± std
# .get("rmse") returns a DataFrame with MultiIndex columns (estimator, aggregate)
dummy_rmse = dummy_report.metrics.get("rmse")
ridge_rmse = ridge_report.metrics.get("rmse")
d_mean = dummy_rmse.xs("mean", axis=1, level=1).iloc[0, 0]
d_std  = dummy_rmse.xs("std",  axis=1, level=1).iloc[0, 0]
r_mean = ridge_rmse.xs("mean", axis=1, level=1).iloc[0, 0]
r_std  = ridge_rmse.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"dummy  RMSE: {d_mean:.4f} ± {d_std:.4f}")
print(f"ridge  RMSE: {r_mean:.4f} ± {r_std:.4f}")

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("03_bob_cv_dummy", dummy_report)
project.put("03_bob_cv_ridge", ridge_report)
