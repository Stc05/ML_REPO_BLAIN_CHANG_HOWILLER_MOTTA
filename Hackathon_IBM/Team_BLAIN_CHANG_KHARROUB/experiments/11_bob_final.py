# %% [markdown]
# # 11_bob_final: train-all + submission for 11b_bob_quad (best variant)
#
# 1. Holdout on 20 % of patients (GroupShuffleSplit), report put as '11_bob_final'.
# 2. Retrain on all labelled data, predict X_test, write the submission.
#
# Model: patient features -> stage 1 (one visit) -> stage 2 (whole patient)
# -> smoothing of the predictions over age.
# Splits are always grouped by patient: the test set only has new patients.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from skore import EstimatorReport, Project, login
from skrub import TableVectorizer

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


# Training statistics
def compute_train_stats(df: pd.DataFrame) -> dict:
    """Rater bias and global off/on ratio, from X only (no target).

    Called on the whole train set, so holdout patients are included too.
    """
    # Bias of a rater = mean gap between their scores and the patient's mean.
    # Using the patient's mean keeps sicker patients from looking like bias.
    pat_off_mean = df.groupby("patient_id")["off"].transform("mean")
    pat_on_mean  = df.groupby("patient_id")["on"].transform("mean")
    off_dev = df["off"] - pat_off_mean
    on_dev  = df["on"]  - pat_on_mean
    rater_off_bias = df.assign(_d=off_dev).groupby("rater_id")["_d"].mean()
    rater_on_bias  = df.assign(_d=on_dev ).groupby("rater_id")["_d"].mean()
    # Fallback ratio for patients who never have off and on at the same visit
    mask = df["off"].notna() & df["on"].notna() & (df["on"] != 0)
    global_ratio = float((df.loc[mask, "off"] / df.loc[mask, "on"]).median())
    return {
        "rater_off_bias": rater_off_bias,
        "rater_on_bias":  rater_on_bias,
        "global_off_on_ratio": global_ratio,
    }


# Feature engineering
def add_features(
    df: pd.DataFrame,
    rater_off_bias: pd.Series,
    rater_on_bias: pd.Series,
    global_off_on_ratio: float,
) -> pd.DataFrame:
    """Add all patient-level engineered features (no target needed or used).

    Sorts within each patient by age; pandas index is preserved.
    NaNs are kept, HGBR handles them.
    """
    df = df.copy()

    # A missing exam says something, keep track of it
    df["off_missing"] = df["off"].isna().astype(int)
    df["on_missing"]  = df["on"].isna().astype(int)
    # age and age_at_diagnosis are almost collinear
    df["disease_duration"] = df["age"] - df["age_at_diagnosis"]

    # Patient level: the mean over ~8 visits is less noisy than one visit
    for col in ("off", "on"):
        grp = df.groupby("patient_id")[col]
        df[f"{col}_pat_mean"]   = grp.transform("mean")
        df[f"{col}_pat_median"] = grp.transform("median")
        df[f"{col}_pat_std"]    = grp.transform("std")
        df[f"{col}_pat_count"]  = grp.transform("count")

    # Visits in time order (age is the only time axis)
    df = df.sort_values(["patient_id", "age"]).copy()
    df["visit_rank"] = df.groupby("patient_id").cumcount()
    df["years_since_first_visit"] = (
        df["age"] - df.groupby("patient_id")["age"].transform("min")
    )

    # Previous / next visit. next is fine: we predict the current visit,
    # not a future one.
    for col in ("off", "on"):
        df[f"prev_{col}"] = df.groupby("patient_id")[col].shift(1)
        df[f"next_{col}"] = df.groupby("patient_id")[col].shift(-1)

    # How fast off goes up with age
    def _slope(sub: pd.DataFrame) -> float:
        mask = sub["off"].notna()
        if mask.sum() < 2:
            return np.nan
        return float(np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off"], 1)[0])

    slope_map = df.groupby("patient_id").apply(_slope)
    df["off_age_slope"] = df["patient_id"].map(slope_map)

    # Line fitted on the patient's visits, read at this visit's age.
    # Also gives a value when off is missing at this visit.
    def _trend_map(sub: pd.DataFrame, col: str) -> pd.Series:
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

    # Remove the rater bias (target is the debiased off score).
    # Unknown rater: bias 0, no correction.
    df["rater_off_bias"] = df["rater_id"].map(rater_off_bias).fillna(0.0)
    df["rater_on_bias"]  = df["rater_id"].map(rater_on_bias).fillna(0.0)
    df["off_rater_corrected"] = df["off"] - df["rater_off_bias"]
    df["on_rater_corrected"]  = df["on"]  - df["rater_on_bias"]

    # Estimate a missing off from on with the patient's own off/on ratio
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


# Helpers
# Stage 1 only sees what was measured at the visit
S1_COLS = [
    "on", "off", "time_since_intake_on", "time_since_intake_off", "ledd",
    "age", "age_at_diagnosis", "disease_duration", "sexM",
    "off_rater_corrected", "on_rater_corrected", "off_missing", "on_missing",
]


def _poly_deg(n: int) -> int | None:
    # degree 2 from 4 points, otherwise it just goes through the noise
    if n >= 4:
        return 2
    if n >= 2:
        return 1
    return None


def _build_s1_features(
    df_pid_age: pd.DataFrame,
    s1_preds: np.ndarray,
    add_quad: bool = False,
) -> pd.DataFrame:
    """Build patient-level s1 features, robust to any input row order."""
    orig_index = df_pid_age.index
    df = df_pid_age.copy()
    df["_s1"] = s1_preds
    df = df.sort_values(["patient_id", "age"])

    df["s1_pat_mean"]       = df.groupby("patient_id")["_s1"].transform("mean")
    df["s1_pat_median"]     = df.groupby("patient_id")["_s1"].transform("median")
    df["prev_s1"]           = df.groupby("patient_id")["_s1"].shift(1)
    df["next_s1"]           = df.groupby("patient_id")["_s1"].shift(-1)
    df["s1_minus_pat_mean"] = df["_s1"] - df["s1_pat_mean"]

    def _trend(sub: pd.DataFrame) -> pd.Series:
        if len(sub) < 2:
            return pd.Series(np.nan, index=sub.index)
        coef = np.polyfit(sub["age"], sub["_s1"], 1)
        return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

    df["s1_trend_at_age"] = df.groupby("patient_id", group_keys=False).apply(_trend)

    # 11b: curved trend, progression is not always linear
    if add_quad:
        def _quad_s1(sub: pd.DataFrame) -> pd.Series:
            deg = _poly_deg(len(sub))
            if deg is None:
                return pd.Series(np.nan, index=sub.index)
            coef = np.polyfit(sub["age"], sub["_s1"], deg)
            return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

        df["s1_quad_at_age"] = df.groupby("patient_id", group_keys=False).apply(_quad_s1)

        def _quad_off_best(sub: pd.DataFrame) -> pd.Series:
            mask = sub["off_best"].notna()
            n = mask.sum()
            deg = _poly_deg(n)
            if deg is None:
                return pd.Series(np.nan, index=sub.index)
            coef = np.polyfit(sub.loc[mask, "age"], sub.loc[mask, "off_best"], deg)
            return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

        df["off_best_quad_at_age"] = df.groupby("patient_id", group_keys=False).apply(_quad_off_best)

    feat_cols = ["s1_pat_mean", "s1_pat_median", "prev_s1", "next_s1",
                 "s1_minus_pat_mean", "s1_trend_at_age"]
    if add_quad:
        feat_cols += ["s1_quad_at_age", "off_best_quad_at_age"]

    return df[feat_cols].reindex(orig_index)


def _smooth_predictions(pred: np.ndarray, df_pid_age: pd.DataFrame) -> np.ndarray:
    """Smooth predictions per patient using polyfit, return in original order.

    The real score changes slowly with age, so jumps between visits are noise.
    """
    orig_index = df_pid_age.index
    df = df_pid_age.copy()
    df["_pred"] = pred
    df = df.sort_values(["patient_id", "age"])

    def _smooth(sub: pd.DataFrame) -> pd.Series:
        deg = _poly_deg(len(sub))
        if deg is None:
            return sub["_pred"]
        coef = np.polyfit(sub["age"], sub["_pred"], deg)
        return pd.Series(np.polyval(coef, sub["age"]), index=sub.index)

    df["_pred_smooth"] = df.groupby("patient_id", group_keys=False).apply(_smooth)
    return df["_pred_smooth"].reindex(orig_index).values


# 11b SmoothedTwoStage (best variant)
class SmoothedTwoStage(BaseEstimator, RegressorMixin):
    """Two-stage model with prediction smoothing and optional quad features.

    X must keep patient_id and age; drop Index before passing.
    """

    def __init__(self, add_quad: bool = False, use_tuned_hgbr: bool = False) -> None:
        self.add_quad = add_quad
        self.use_tuned_hgbr = use_tuned_hgbr

    def _make_stage1(self) -> HistGradientBoostingRegressor:
        if self.use_tuned_hgbr:
            return HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.05, random_state=0
            )
        return HistGradientBoostingRegressor(random_state=0)

    def _make_stage2(self):
        if self.use_tuned_hgbr:
            return make_pipeline(
                TableVectorizer(),
                HistGradientBoostingRegressor(
                    max_iter=500, learning_rate=0.05, random_state=0
                ),
            )
        from skrub import tabular_pipeline
        return tabular_pipeline("regressor")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SmoothedTwoStage":
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        # stage 1 on all rows, used at predict time
        s1_cols = [c for c in S1_COLS if c in X.columns]
        self.stage1_ = self._make_stage1()
        self.stage1_.fit(X[s1_cols], y)

        # Out-of-fold s1 to train stage 2: each patient is predicted by a model
        # that never saw them, like on the test set. Otherwise s1 is too good
        # on train and stage 2 trusts it too much.
        oof_s1 = np.full(len(X), np.nan)
        for tr_idx, val_idx in GroupKFold(n_splits=5).split(X, y, groups=X["patient_id"]):
            m = clone(self.stage1_)
            m.fit(X.iloc[tr_idx][s1_cols], y.iloc[tr_idx])
            oof_s1[val_idx] = m.predict(X.iloc[val_idx][s1_cols])

        pid_age = X[["patient_id", "age"]].copy()
        if self.add_quad and "off_best" in X.columns:
            pid_age = X[["patient_id", "age", "off_best"]].copy()

        # patient_id removed: useless for patients the model has never seen
        s1_feats = _build_s1_features(pid_age, oof_s1, add_quad=self.add_quad)
        X2 = X.drop(columns=["patient_id"]).join(s1_feats)
        self.stage2_ = self._make_stage2()
        self.stage2_.fit(X2, y)
        self.s1_cols_ = s1_cols
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X.reset_index(drop=True)

        # new patients here, no need for out-of-fold
        s1 = self.stage1_.predict(X[self.s1_cols_])
        pid_age = X[["patient_id", "age"]].copy()
        if self.add_quad and "off_best" in X.columns:
            pid_age = X[["patient_id", "age", "off_best"]].copy()

        s1f = _build_s1_features(pid_age, s1, add_quad=self.add_quad)
        raw_pred = self.stage2_.predict(X.drop(columns=["patient_id"]).join(s1f))
        return _smooth_predictions(raw_pred, X[["patient_id", "age"]])


# 1. Build X_full / y for training
train_stats = compute_train_stats(visits.drop(columns=["target"]))
visits_fe = add_features(visits.drop(columns=["target"]), **train_stats)
y = visits.loc[visits_fe.index, "target"]   # rows were reordered
X_full = visits_fe.drop(columns=["Index"])   # keep patient_id and age

# 2. Holdout on 20 % of patients -> EstimatorReport
# Grouped split: a random row split put the same patient on both sides (5.69 in exp 10)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(gss.split(X_full, y, groups=X_full["patient_id"]))

X_tr, y_tr = X_full.iloc[train_idx], y.iloc[train_idx]
X_te, y_te = X_full.iloc[test_idx],  y.iloc[test_idx]

report = EstimatorReport(
    SmoothedTwoStage(add_quad=True, use_tuned_hgbr=True),
    X_train=X_tr,
    y_train=y_tr,
    X_test=X_te,
    y_test=y_te,
)

project = Project(
    name="bobathon-esilv",
    mode="hub",
    workspace=skore_cfg["workspace"],
)
# overwrites the hub key, the Kaggle file came from estimators/69352
project.put("11_bob_final", report)

rmse_val = report.metrics.get("rmse")
if hasattr(rmse_val, "iloc"):
    rmse_val = rmse_val.iloc[0, 0]
print(f"Grouped-holdout RMSE (20% patients): {float(rmse_val):.4f}")

# 3. Retrain on all training data
final = clone(report.estimator_).fit(X_full, y)

# 4. Test features (rater bias from train), predict, back to Index order
test_fe = add_features(X_test_raw, **train_stats)
test_index_col = test_fe["Index"].copy()
X_test_features = test_fe.drop(columns=["Index"])   # keep patient_id for s1 features

preds = final.predict(X_test_features)

pred_df = pd.DataFrame({"Index": test_index_col.values, "target": preds})
pred_df = pred_df.sort_values("Index").reset_index(drop=True)

# 5. Write submission and run checks
out_path = PROJECT_ROOT / "submissions" / "11_bob_final.csv"
out_path.parent.mkdir(exist_ok=True)
pred_df.to_csv(out_path, index=False)

n_rows   = len(pred_df)
n_nan    = int(pred_df["target"].isna().sum())
sample   = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
order_ok = (pred_df["Index"].values == sample["Index"].values).all()

print(f"Rows:      {n_rows}  (expected 11013)")
print(f"NaN preds: {n_nan}   (expected 0)")
print(f"Index order matches sample_submission: {order_ok}")
