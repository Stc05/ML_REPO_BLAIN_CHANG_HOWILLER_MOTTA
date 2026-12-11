# %% [markdown]
# # 02_bob_ridge: Ridge regression with alpha sweep
#
# DAY2 steps 1 + 2: median-imputed Ridge, alpha sweep [0.1, 1, 10, 100],
# comparison report vs dummy, Kaggle submission.
#
# Splitter: random row holdout (splitter=0.2), matching 01_dummy.
# on/off are measured at the same visit and present in X_test, not leakage.

# %%
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from skore import Project, evaluate, login

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Credentials
skore_cfg = json.loads((PROJECT_ROOT / ".skore").read_text())
os.environ.setdefault("SKORE_HUB_API_KEY", skore_cfg["api_key"])
os.environ.setdefault("SKORE_HUB_URI", skore_cfg["hub_url"])

login(mode="hub")

# Data (same loading as 01_dummy)
X_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
y_train_raw = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv")
X_test = pd.read_csv(PROJECT_ROOT / "data" / "X_test.csv")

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

# Alpha sweep
ALPHAS = [0.1, 1, 10, 100]
ridge_reports = {}
rmse_per_alpha = {}

for alpha in ALPHAS:
    ridge = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=alpha))
    rep = evaluate(ridge, X, y, splitter=0.2)
    rmse_val = rep.metrics.rmse()
    ridge_reports[alpha] = (ridge, rep, rmse_val)
    rmse_per_alpha[alpha] = rmse_val
    print(f"alpha={alpha:6.1f}  RMSE={rmse_val:.4f}")

# Pick best alpha
best_alpha = min(rmse_per_alpha, key=rmse_per_alpha.get)
best_ridge, best_report, best_rmse = ridge_reports[best_alpha]
print(f"\nChosen alpha: {best_alpha}  (RMSE={best_rmse:.4f})")

# Hub project
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)

# Comparison report: dummy vs best Ridge (local only)
dummy = DummyRegressor(strategy="mean")
comparison_report = evaluate(
    {"dummy": dummy, "ridge": best_ridge},
    X,
    y,
    splitter=0.2,
)
print("\nDummy vs Ridge comparison:")
print(comparison_report.metrics.summarize())

# Best Ridge EstimatorReport -> hub
project.put("02_bob_ridge", best_report)

# Kaggle submission
final = clone(best_ridge).fit(X, y)
submission = pd.DataFrame({
    "Index": X_test["Index"],
    "target": final.predict(X_test[FEATURE_COLS]),
})
submission_path = PROJECT_ROOT / "submissions" / "02_bob_ridge.csv"
submission_path.parent.mkdir(exist_ok=True)
submission.to_csv(submission_path, index=False)
print(f"Submission written to {submission_path}")
