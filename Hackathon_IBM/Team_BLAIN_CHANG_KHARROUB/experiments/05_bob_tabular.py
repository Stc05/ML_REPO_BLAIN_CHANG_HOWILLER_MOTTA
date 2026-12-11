# %% [markdown]
# # 05_bob_tabular: skrub tabular_pipeline with mixed types
#
# DAY2 step 5: TableVectorizer + HGBR via skrub.tabular_pipeline("regressor").
# Adds categorical features (gene, cohort, rater_id) that Ridge and numeric HGBR
# never saw. Same GroupKFold(5) cv_splits on patient_id.

# %%
import json
import os
from pathlib import Path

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
y = visits["target"]

# Full feature set: drop identifiers and target, keep categoricals
X_full = visits.drop(columns=["Index", "patient_id", "target"])

# Patient-grouped CV splits
cv_splits = list(GroupKFold(n_splits=5).split(X_full, y, groups=visits["patient_id"]))

# Evaluate
model = tabular_pipeline("regressor")
report = evaluate(model, X_full, y, splitter=cv_splits)

# Print RMSE mean ± std
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"tabular  RMSE: {mean:.4f} ± {std:.4f}")

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("05_bob_tabular", report)
