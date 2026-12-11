# %% [markdown]
# # 07_bob_final: final tabular_pipeline, train-all + submission
#
# 1. Evaluates tabular_pipeline("regressor") with a 0.2 holdout split.
# 2. Retrains on all labelled data, predicts on X_test, writes submission.

# %%
import json
import os
from pathlib import Path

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

visits = X_train_raw.merge(y_train_raw, on="Index")
y = visits["target"]

# Full feature set: drop identifiers and target, keep categoricals
X_full = visits.drop(columns=["Index", "patient_id", "target"])

# 1. Evaluate with 0.2 holdout
model = tabular_pipeline("regressor")
report = evaluate(model, X_full, y, splitter=0.2)

project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("07_bob_final", report)

# Print RMSE
rmse_val = report.metrics.get("rmse")
# holdout split returns a scalar; cross-val returns a DataFrame
if hasattr(rmse_val, "iloc"):
    rmse_val = rmse_val.iloc[0, 0]
print(f"RMSE: {float(rmse_val):.4f}")
print(f"URL:  {skore_cfg['hub_url']}")

# 2. Retrain on all data, predict on test set
X_test = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
test_index = X_test["Index"]
X_test_features = X_test.drop(columns=["Index", "patient_id"])

final = clone(model).fit(X_full, y)
predictions = final.predict(X_test_features)

submission = pd.DataFrame({"Index": test_index, "target": predictions})
out_path = PROJECT_ROOT / "submissions" / "07_bob_final.csv"
submission.to_csv(out_path, index=False)
print(f"Submission written: {out_path}  ({len(submission)} rows)")
