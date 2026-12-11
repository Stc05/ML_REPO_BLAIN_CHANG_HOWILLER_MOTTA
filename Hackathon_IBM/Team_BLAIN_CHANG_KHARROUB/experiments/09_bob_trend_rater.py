# %% [markdown]
# # 09_bob_trend_rater: trend + rater-bias + off-from-on features
#
# Extends 08_bob_patient_feats with:
#   1. Per-patient off/on trend (predicted value at each visit age via polyfit).
#   2. Rater bias correction: off/on deviation from patient mean, per rater.
#   3. off estimated from on via per-patient off/on ratio (fallback: global median).
#   4. Missingness flags: off_missing, on_missing.
#
# Rater bias and global ratio use X only (no target). They are passed to
# add_features as arguments, and the test set reuses the training values.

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


# Feature engineering
def compute_train_stats(df: pd.DataFrame) -> dict:
    """Compute rater bias and global off/on ratio from X only (no target).

    Parameters
    ----------
    df : DataFrame with raw X columns (no target), no index manipulation yet.

    Returns
    -------
    dict with keys 'rater_off_bias', 'rater_on_bias', 'global_off_on_ratio'.
    """
    # per-patient mean off/on (over the training subset)
    pat_off_mean = df.groupby("patient_id")["off"].transform("mean")
    pat_on_mean  = df.groupby("patient_id")["on"].transform("mean")

    off_dev = df["off"] - pat_off_mean
    on_dev  = df["on"]  - pat_on_mean

    rater_off_bias = df.assign(_d=off_dev).groupby("rater_id")["_d"].mean().rename("rater_off_bias")
    rater_on_bias  = df.assign(_d=on_dev ).groupby("rater_id")["_d"].mean().rename("rater_on_bias")

    # global median of off/on ratio (where both present)
    mask = df["off"].notna() & df["on"].notna() & (df["on"] != 0)
    global_ratio = float((df.loc[mask, "off"] / df.loc[mask, "on"]).median())

    return {
        "rater_off_bias": rater_off_bias,
        "rater_on_bias":  rater_on_bias,
        "global_off_on_ratio": global_ratio,
    }


def add_features(
    df: pd.DataFrame,
    rater_off_bias: pd.Series,
    rater_on_bias: pd.Series,
    global_off_on_ratio: float,
) -> pd.DataFrame:
    """Add all patient-level engineered features.

    Parameters
    ----------
    df : Raw X columns (patient_id, age, age_at_diagnosis, on, off, …), NO target.
    rater_off_bias, rater_on_bias : per-rater bias Series indexed by rater_id,
        computed from training data only.
    global_off_on_ratio : fallback off/on ratio from training data.

    Sorts rows within each patient by age; pandas index is preserved.
    """
    df = df.copy()

    # 0. Missingness flags (before any imputation)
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
    def _trend_map(sub: pd.DataFrame, col: str):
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

    # 7. Rater bias correction
    df["rater_off_bias"] = df["rater_id"].map(rater_off_bias).fillna(0.0)
    df["rater_on_bias"]  = df["rater_id"].map(rater_on_bias).fillna(0.0)
    df["off_rater_corrected"] = df["off"] - df["rater_off_bias"]
    df["on_rater_corrected"]  = df["on"]  - df["rater_on_bias"]

    # 8. off estimated from on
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


# Compute training stats
train_stats = compute_train_stats(visits.drop(columns=["target"]))

# Build X_full / y
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]   # realign after sort_values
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
project.put("09_bob_trend_rater", report)

# Print RMSE mean ± std and comparison
rmse_df = report.metrics.get("rmse")
mean = rmse_df.xs("mean", axis=1, level=1).iloc[0, 0]
std  = rmse_df.xs("std",  axis=1, level=1).iloc[0, 0]
print(f"09_bob_trend_rater  RMSE: {mean:.4f} ± {std:.4f}")
print(f"08_bob_patient_feats RMSE: 4.5100 ± 0.0500  (reference)")
delta = mean - 4.51
sign = "▲ worse" if delta > 0 else "▼ better"
print(f"Delta vs 08: {delta:+.4f}  ({sign})")

# Top-10 permutation importances
perm = report.inspection.permutation_importance(
    data_source="test", n_repeats=3, max_samples=0.3, seed=0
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
