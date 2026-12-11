# EDA: Parkinson's disease UPDRS-III motor score

Data exploration done before choosing a model.
Raw data: `data/X_train.csv`, `data/y_train.csv`, `data/X_test.csv`.
Interactive reports: [eda_train.html](eda_train.html) and [eda_test.html](eda_test.html)

## Dataset

| Split | Rows | Columns |
|---|---|---|
| Train (X + y) | 44,590 | 12 features + 1 target |
| Test (X only) | 11,013 | 12 features |

The target is `target`, a continuous UPDRS-III motor score.

## Columns

| Column | Type | Missing (train) | Unique values | Notes |
|---|---|---|---|---|
| `patient_id` | string | 0 % | 5,576 | Same patient on several rows, one per visit |
| `cohort` | string | 0 % | 2 | Two cohorts, A and B |
| `sexM` | int | 0 % | 2 | Sex, 1 for male |
| `gene` | string | 32.4 % | 4 | Genetic mutation |
| `age_at_diagnosis` | float | 5.2 % | 563 | |
| `age` | float | 0 % | 1,150 | Age at the visit |
| `ledd` | float | 36.6 % | 1,320 | Daily L-dopa equivalent dose |
| `time_since_intake_on` | float | 46.4 % | 64 | Hours since the last dose, ON exam |
| `time_since_intake_off` | float | 78.8 % | 178 | Hours since the last dose, OFF exam |
| `rater_id` | string | 0 % | 50 | Clinician who did the exam |
| `on` | float | 29.6 % | 83 | UPDRS-III score in the ON state |
| `off` | float | 42.4 % | 101 | UPDRS-III score in the OFF state |
| `target` | float | 0 % | 867 | Score to predict |

Missing rates are about the same in train and test. For some columns, like `time_since_intake_off`, values look missing for a reason and not at random.

## Target

- Continuous, from 0 to 109.5
- Mean 37.5, median 37.3, std 16.5
- IQR 25.6 to 49.3
- Almost symmetric. Scores above 75 are rare, about 200 rows out of 44,590.
- No missing values

No log transform needed.

## Structure

- There is no date column.
- `patient_id` has 5,576 values for 44,590 rows, so about 8 visits per patient. Rows of the same patient are not independent. This is the most important point of the EDA.
- `rater_id` (50 raters) can also add rater-level variation.

## Links with the target

| Feature | Pearson r | Cramér V | Comment |
|---|---|---|---|
| `off` | 0.871 | 0.41 | Very strong. Same-visit OFF score, available in X_test, not a leak. |
| `on` | 0.669 | 0.37 | Strong. Same-visit ON score, available in X_test. |
| `ledd` | 0.298 | 0.24 | Moderate |
| `age` | 0.310 | 0.11 | Moderate |
| `age_at_diagnosis` | 0.133 | 0.05 | Weak |
| `time_since_intake_on` | ~0.00 | 0.18 | No linear link, but some link in Cramér V |
| `cohort` | | 0.09 | Weak |
| `gene` | | 0.05 | Very weak |
| `sexM` | ~0.00 | 0.02 | None |

Between features:
- `age_at_diagnosis` and `age`: r = 0.94, almost the same information.
- `on` and `off`: r = 0.87, both are UPDRS-III scores under different drug states.

Why `off` is so close to the target: the target is the true OFF score after removing rater and timing biases. It is a corrected version of the same-visit OFF exam. `off` and `on` are both available at prediction time.

## What this means for the model

1. Several visits per patient, so use `GroupKFold` on `patient_id`. A plain `KFold` would put the same patient in train and validation and give a score that is too good.
2. Continuous, almost symmetric target, so RMSE (and MAE) without a transform.
3. Many missing values (`time_since_intake_off` 79 %, `time_since_intake_on` 46 %, `off` 42 %, `ledd` 37 %, `gene` 32 %, `on` 30 %). We need imputation or a model that handles NaN, like gradient boosting.
4. `age` and `age_at_diagnosis` are almost collinear. `disease_duration = age - age_at_diagnosis` is probably more useful.
5. Keep `on` and `off`. They carry most of the signal because the target is the corrected OFF score of the same visit.
6. `rater_id` adds noise from each rater. A tree model can learn it. A linear model would need target encoding or one coefficient per rater.

## Open questions

1. Is the target the score of the current visit or of a future one? `off` and `on` of the same visit are in X_test, so it looks like the current visit.
2. Where does the gap between `off` and the target come from? Probably rater bias and the time since the last dose. Experiments 09 to 11 work on this.
3. What are cohorts A and B? Maybe two studies with different protocols.
4. Is `gene` missing because some patients were never tested, or at random? This changes how to fill it.
