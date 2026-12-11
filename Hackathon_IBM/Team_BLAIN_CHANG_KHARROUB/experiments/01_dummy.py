# %% [markdown]
# # 01_dummy: DummyRegressor(strategy="mean")
#
# Baseline floor: always predicts the training-set mean.
# Establishes the RMSE any real model must beat.
#
# Splitter: random row holdout (splitter=0.2) as prescribed by the lab
# guide for 01_dummy and 02_ridge, the patient-grouped CV comes later.

# %%
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from skore import Project, evaluate, login

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load credentials from .skore
skore_cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ.setdefault("SKORE_HUB_API_KEY", skore_cfg["api_key"])
os.environ.setdefault("SKORE_HUB_URI", skore_cfg["hub_url"])

login(mode="hub")

# Load data
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
X_test = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")
sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")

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

# Evaluate
dummy = DummyRegressor(strategy="mean")
report = evaluate(dummy, X, y, splitter=0.2)

# Print RMSE
rmse = report.metrics.rmse()
print("RMSE:", rmse)

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("01_dummy", report)

# Kaggle submission
# Refit on all training data (no CV split) and predict test visits.
dummy_full = DummyRegressor(strategy="mean")
dummy_full.fit(X, y)

X_test_features = X_test[FEATURE_COLS]
predictions = dummy_full.predict(X_test_features)

submission = pd.DataFrame({
    "Index": X_test["Index"],
    "target": predictions,
})
submission_path = PROJECT_ROOT / "submissions" / "01_dummy.csv"
submission.to_csv(submission_path, index=False)
print(f"Submission written to {submission_path}")
