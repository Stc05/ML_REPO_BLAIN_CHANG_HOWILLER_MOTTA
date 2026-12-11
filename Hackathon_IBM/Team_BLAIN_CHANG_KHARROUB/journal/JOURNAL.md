# JOURNAL

Index of all experiments. Details are in [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md), code is in `experiments/`.

## Status

- Project: Parkinson's disease UPDRS-III motor score regression
- Goal: predict the debiased true OFF MDS-UPDRS motor score (`target`) for each visit
- Last experiment: 11_bob_final, done
- Last result: CV RMSE 3.73 ± 0.08 (11b_bob_quad, GroupKFold 5), holdout RMSE 3.74 (20 % of patients)

- Workspace decisions (fixed unless we change our mind):
  - tabular library: pandas - recorded: 2026-10-13
  - env manager: pip+venv - recorded: 2026-10-13
  - agent feature: <installed> - recorded: <YYYY-MM-DD>
  - optional features: <name1, name2 | none> - recorded: <YYYY-MM-DD>
  - package name (`src/<pkg>/`): <pkg> - recorded: <YYYY-MM-DD>
  - skore mode: hub - recorded: 2026-10-13
  - skore hub workspace: blain_chang_kharroubi - recorded: 2026-10-13
  - skore mlflow tracking uri: <mlflow-tracking-uri | n/a> - recorded: <YYYY-MM-DD>
  - student prior: <beginner | some-sklearn | comfortable> - recorded: <YYYY-MM-DD>
  - CV splitter family: GroupKFold - recorded: 2026-10-13

## Data understanding (EDA)

- Status: done - 2026-10-13
- Summary: 44,590 train rows, 12 features, continuous target (mean 37.5, std 16.5). About 8 visits per patient, so GroupKFold on `patient_id`. Many missing values: `time_since_intake_off` 79 %, `off` 42 %, `on` 30 %. `off` has r = 0.87 with the target. `on` and `off` are same-visit scores present in X_test, not a leak.
- Report: [data/eda.md](../data/eda.md)

## History

| Stem | Idea | Status | Result |
|---|---|---|---|
| `01_dummy` | Always predict the mean | done | RMSE 16.48 (row holdout 20 %) |
| `02_bob_ridge` | Ridge (alpha 0.1 to 100) + median imputation | done | RMSE 10.49 (row holdout 20 %, alpha 0.1) |
| `03_bob_grouped_cv` | Dummy and Ridge with GroupKFold(5) on patient_id | done | dummy 16.50 ± 0.34, Ridge 10.60 ± 0.27 |
| `04_bob_hgbr` | HGBR, NaN kept | done | RMSE 7.76 ± 0.15 |
| `05_bob_tabular` | skrub tabular_pipeline, text columns added | done | RMSE 7.53 ± 0.13 |
| `06_bob_dataops` | Same model as a DataOps graph | done | RMSE 7.54 ± 0.15 |
| `07_bob_final` | First submission with tabular_pipeline | done | Holdout RMSE 7.38 (row holdout 20 %) |
| `08_bob_patient_feats` | Patient features, previous and next visit, off slope | done | CV RMSE 4.53 ± 0.06 |
| `08_bob_patient_feats_final` | Holdout, retrain, submission for 08 | done | Holdout RMSE 4.02 |
| `09_bob_trend_rater` | Trend, rater bias, off from on | done | CV RMSE 4.34 ± 0.08 |
| `09_bob_trend_rater_final` | Holdout, retrain, submission for 09 | done | Holdout RMSE 3.85 |
| `10_bob_two_stage` | Stage 1 per visit, stage 2 per patient | done | CV RMSE 3.99 ± 0.07 |
| `10_bob_two_stage_final` | Holdout, retrain, submission for 10 | done | Holdout RMSE 3.96 (20 % of patients) |
| `11_bob_quad_smooth` | Smoothing (11a), quadratic features and tuned HGBR (11b) | done | 11a 3.87 ± 0.07, 11b 3.73 ± 0.08 |
| `11_bob_final` | Holdout, retrain, submission for 11b | done | Holdout RMSE 3.74 (20 % of patients) |

## Backlog

| # | Item | Source |
|---|---|---|
| B1 | Ablation of the four feature groups of 09 | error analysis |
| B2 | Compute rater bias inside each CV fold | error analysis |
| B3 | Shrink the bias of raters with few patients | error analysis |
| B4 | Work on visits without `off` (RMSE 4.51 vs 3.56) | `10_bob_two_stage` |
