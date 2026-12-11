# Experiment log: Parkinson's UPDRS-III regression

The observations for experiments 08 to 11 came from error analyses done with Claude (outside Bob). The code was written and run in Bob.

Each experiment lists what we noticed, what we changed and the result. Unless said otherwise, RMSE is from GroupKFold(5) on `patient_id`.

## 01 Dummy baseline

We needed a floor score before anything else.

Change: `DummyRegressor(strategy="mean")`, always predicts the training mean. Random 20 % row holdout.

RMSE: 16.48 (row holdout)

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/67425

## 02 Ridge

The dummy ignores all columns. Any real model has to use them.

Change: `SimpleImputer(median)` + `Ridge`, alpha tested on 0.1, 1, 10 and 100. Same row holdout.

RMSE: 10.49 (row holdout, alpha = 0.1), so 6 points better than the dummy. Alpha barely changes anything.

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/67797

## 03 Patient-grouped CV

A random row split puts visits of the same patient in train and validation. Kaggle tests on new patients, so the score was too optimistic.

Change: same dummy and Ridge, evaluated with GroupKFold(5) on `patient_id`.

RMSE: dummy 16.50 ± 0.34, Ridge 10.60 ± 0.27. Ridge gets slightly worse, which is the honest score. Every experiment after this one uses grouped CV.

Reports: [dummy](https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/67896), [ridge](https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/67914)

## 04 HistGradientBoosting

Ridge fills missing values with the median. But a missing `on` or `off` exam means something, and the median hides it.

Change: `HistGradientBoostingRegressor(random_state=0)` on the same 8 columns. No imputation, HGBR handles NaN itself.

RMSE: 7.76 ± 0.15, 2.84 better than Ridge.

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/68018

## 05 skrub tabular_pipeline

`gene`, `cohort` and `rater_id` were not used because they are text columns.

Change: `skrub.tabular_pipeline("regressor")`, so TableVectorizer + HGBR on all columns except `Index` and `patient_id`.

RMSE: 7.53 ± 0.13, 0.23 better.

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/68094

## 06 DataOps graph

Same model as 05. The CV splits and groups were a separate object that could get out of sync after a copy-paste.

Change: same pipeline written as a skrub DataOps graph, with GroupKFold(5) and the patient groups set in `mark_as_X`.

RMSE: 7.54 ± 0.15, same as 05. This is a code change, not a model change.

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/68241

## 07 First submission

No Kaggle submission yet.

Change: model 05 trained on all the data, evaluated on a random 20 % row holdout, written to `submissions/07_bob_final.csv`.

RMSE: 7.38 (row holdout, not comparable with grouped CV)

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/68390

## 08 Patient-level features

Each visit was predicted alone, while a patient has about 8 visits. The model did not know how the patient's scores changed over time.

Change: new features on top of `tabular_pipeline`, all from X columns:
- `disease_duration`
- mean, median, std and count of `off` and `on` per patient
- `visit_rank`, `years_since_first_visit`
- previous and next visit: `prev_off`, `prev_on`, `next_off`, `next_on`
- slope of `off` against age per patient

RMSE: 4.53 ± 0.06, 3 points better. This is the biggest gain of the project.

Top permutation importances: `off_pat_mean` 0.371, `on` 0.074, `off` 0.061, `visit_rank` 0.032, `prev_on` 0.031, `prev_off` 0.028. The patient's mean `off` is far ahead.

A first run (cross-validations/68716, RMSE 16.76) had a bug in how y was aligned and was replaced.

Final run: holdout RMSE 4.02, `submissions/08_bob_patient_final.csv`

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/85704

## 09 Trend, rater bias, off from on

Late visits were predicted badly because the model had no progression trend. Some raters also score higher or lower than others.

Change: four groups of features on top of 08:
- A line `off ~ age` (and `on ~ age`) fitted per patient, read at each visit's age: `off_trend_at_age`, `on_trend_at_age`.
- Rater bias: mean gap between a rater's scores and each patient's mean. Gives `rater_off_bias`, `rater_on_bias`, `off_rater_corrected`, `on_rater_corrected`.
- A missing `off` estimated from `on` with the patient's median off/on ratio: `off_from_on`, `off_best`.
- Missing flags: `off_missing`, `on_missing`.

The rater bias only uses X, not the target. It is computed once on the whole train set before the CV split, so the validation folds also take part in it. No target leakage, but the CV may be slightly optimistic.

RMSE: 4.34 ± 0.08, 0.19 better.

Top permutation importances: `off_trend_at_age` 0.170, `off_pat_mean` 0.070, `on` 0.050, `off_best` 0.041, `on_trend_at_age` 0.029. The trend now beats the plain mean.

Final run: holdout RMSE 3.85 (random row split), https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/68964, `submissions/09_bob_trend_rater_final.csv`

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/85943

## 10 Two-stage model

The measured `off` depends on when the drug was taken (`time_since_intake_off`). So patient averages of `off` are biased by the intake schedule. One model has to separate the visit conditions from the patient's real state at the same time.

Change: two models in a row.
- Stage 1: HGBR on visit columns only (`on`, `off`, `time_since_intake_on`, `time_since_intake_off`, `ledd`, `age`, `age_at_diagnosis`, `disease_duration`, `sexM`, rater-corrected scores, missing flags). It gives a first estimate `s1` per visit.
- To train stage 2, `s1` is predicted out-of-fold with an inner GroupKFold(5). Each patient is predicted by a model that never saw them. Otherwise `s1` looks too good on train.
- Stage 2: `tabular_pipeline` on all 09 features plus per-patient summaries of `s1` (`s1_pat_mean`, `s1_pat_median`, `prev_s1`, `next_s1`, `s1_minus_pat_mean`, `s1_trend_at_age`).

RMSE: 3.99 ± 0.07, 0.35 better.

RMSE with `off` present: 3.56 (25,677 visits). With `off` missing: 4.51 (18,913 visits). Visits without `off` are still the hardest.

Final run: holdout on 20 % of patients (`GroupShuffleSplit`), RMSE 3.96, https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/69150, `submissions/10_bob_two_stage_final.csv`. A first random row holdout gave 5.69. Patients were on both sides of the split while stage 1 used grouped predictions, so that number was wrong.

Report: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/69054

## 11 Smoothing and quadratic features

A patient's real score changes slowly with age, but the predictions jump from one visit to the next. Putting them on a curve should remove noise.

Change: two versions.
- 11a: model 10, then the predictions of each patient are fitted with a polynomial in age. Degree 2 with 4 visits or more, degree 1 with 2 or 3, unchanged with 1 visit.
- 11b: 11a, plus two features (`s1_quad_at_age`, `off_best_quad_at_age`) and HGBR with `max_iter=500, learning_rate=0.05` in both stages.

RMSE: 11a 3.87 ± 0.07, 11b 3.73 ± 0.08. That is 0.12 and 0.26 better than 10.

Reports:
- 11a: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/69339
- 11b: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/cross-validations/69346
- Final holdout: https://skore.probabl.ai/blain_chang_kharroubi/bobathon-esilv/estimators/69352

## Final submission

`submissions/11_bob_final.csv` uses `SmoothedTwoStage(add_quad=True, use_tuned_hgbr=True)`. It was checked on a holdout of 20 % of patients (`GroupShuffleSplit`, `random_state=0`) with RMSE 3.74, then retrained on all the labelled visits. The file has 11,013 rows, no NaN, sorted by `Index` like `sample_submission.csv`.

To rerun it, activate `.venv/` (see `docs/SETUP.md`) and run `python experiments/11_bob_final.py`. This overwrites the `11_bob_final` key on the hub. The Kaggle file came from estimators/69352, so change the key in `project.put(...)` if you want to keep that report.

## Summary

| Experiment | Idea | Evaluation | RMSE |
|---|---|---|---|
| 01_dummy | Always predict the mean | row holdout | 16.48 |
| 02_bob_ridge | Ridge + median imputation | row holdout | 10.49 |
| 03_bob_grouped_cv | Same models, grouped CV | GroupKFold | 10.60 ± 0.27 |
| 04_bob_hgbr | HGBR, NaN kept | GroupKFold | 7.76 ± 0.15 |
| 05_bob_tabular | tabular_pipeline, text columns added | GroupKFold | 7.53 ± 0.13 |
| 06_bob_dataops | Same model as a DataOps graph | GroupKFold | 7.54 ± 0.15 |
| 07_bob_final | First submission | row holdout | 7.38 |
| 08_bob_patient_feats | Patient features, previous and next visit | GroupKFold | 4.53 ± 0.06 |
| 09_bob_trend_rater | Trend, rater bias, off from on | GroupKFold | 4.34 ± 0.08 |
| 10_bob_two_stage | Two stages with out-of-fold s1 | GroupKFold | 3.99 ± 0.07 |
| 11a_bob_smooth | Smoothing per patient | GroupKFold | 3.87 ± 0.07 |
| 11b_bob_quad | Smoothing, quadratic features, tuned HGBR | GroupKFold | 3.73 ± 0.08 |
