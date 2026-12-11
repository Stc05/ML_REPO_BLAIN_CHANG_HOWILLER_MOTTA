# %% [markdown]
# # 06_bob_dataops: skrub DataOps with GroupKFold baked in
#
# DAY2 step 6: GroupKFold(5) on patient_id attached directly to the DataOp
# via mark_as_X(cv=..., split_kwargs={"groups": ...}).
# evaluate(pred) reads cv/groups from the graph, no separate cv_splits list.

# %%
import json
import os
from pathlib import Path

import pandas as pd
import skrub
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

# DataOps graph
data = skrub.var("visits", visits)
groups = data["patient_id"]

X_op = data.drop("target", axis=1).skb.mark_as_X(
    cv=GroupKFold(n_splits=5),
    split_kwargs={"groups": groups},
)
y_op = data["target"].skb.mark_as_y()

pred = (
    X_op.drop("Index", axis=1)
    .drop("patient_id", axis=1)
    .skb.apply(skrub.TableVectorizer())
    .skb.apply(HistGradientBoostingRegressor(random_state=0), y=y_op)
)

# Evaluate, cv/groups come from the graph via make_learner
learner = pred.skb.make_learner()
report = evaluate(learner, data={"visits": visits})

# Print RMSE mean ± std
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"dataops  RMSE: {mean:.4f} ± {std:.4f}")

# Push to hub
project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
project.put("06_bob_dataops", report)
