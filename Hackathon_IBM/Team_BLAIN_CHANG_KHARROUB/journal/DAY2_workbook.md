# Day 2 workbook answers

## Step 1. Ridge

**1. By what percentage does Ridge lower the RMSE compared with the dummy? Is that a big win or a small one?**

Ridge lowers the RMSE from 16.48 to 10.49. That is about 36% less error. It is a big win for a simple model.

**2. Look at the Ridge coefficients. Which feature has the largest weight in absolute value? Is the sign of the `off` and `on` coefficients what you expected clinically?**

The largest raw coefficient is `time_since_intake_on` (+1.70). The `on` and `off` coefficients are positive. This makes sense. A patient with a high measured score usually has a high true OFF score.

**3. The features were not scaled. Why does that mean you cannot read "`age` matters more than `ledd`" straight off the raw coefficient sizes?**

The columns use different units. `ledd` is in mg, `age` is in years and the delays are in hours. A coefficient depends on the unit. So we must scale the columns before we compare coefficients.

## Step 2. Alpha

**1. Across the `alpha` values you tried, how much does RMSE actually move? Why might `alpha` matter so little with only a few features and thousands of rows?**

The RMSE almost does not move between alpha 0.1 and 100. We have 8 columns and 44,000 rows. The model does not overfit, so regularisation has little to fix.

**2. Did the coefficients change much between the smallest and largest `alpha`? Compare them on the hub.**

No. The coefficients are almost the same for every alpha.

## Step 3. Grouped CV

**1. Compare grouped-CV RMSE with the random-split RMSE from the Day 1 dummy and steps 1–2. Which model's score changed more?**

The dummy goes from 16.48 to 16.50. Ridge goes from 10.49 to 10.60. Ridge changed more. A real model can learn patient patterns on a random split. The dummy learns nothing, so it does not change.

**2. Which of the two estimates (random split or grouped CV) is closer to your Kaggle public score? What does that tell you about which one to trust from now on?**

Our Kaggle public score for Ridge is 10.348. The random split (10.49) is a bit closer than grouped CV (10.60). But the gap is small. It is smaller than the fold spread of grouped CV (± 0.27), so it is mostly noise. Ridge is a simple model and cannot memorise patients much. That is why both estimates are close here. We still trust grouped CV from now on. Kaggle tests on new patients, like grouped CV. With stronger models that use patient patterns, a random split would look too good.

## Step 4. HistGradientBoosting

**1. Does HGBR beat Ridge on every fold, or only on average?**

HGBR beats Ridge on every fold. Its fold scores are 7.6 to 7.9. Ridge is 10.3 to 11.0.

**2. Compare fit and predict times. How much slower is HGBR? Is the gain worth it here?**

HGBR takes about 0.9 s per fold. Ridge takes 0.03 s. HGBR is about 30 times slower but still very fast. The gain is clearly worth it.

**3. Look at the feature importance (permutation importance). Which features does HGBR rely on most? Is that ranking different from the Ridge coefficients?**

HGBR uses mostly `off`, then `on`, then `age`. The Ridge ranking was different. But Ridge coefficients were not scaled, so permutation importance is the fairer ranking.

## Step 5. tabular_pipeline

**1. Compare this report with the numeric-only HGBR from step 4. Did adding `gene` and `cohort` lower the RMSE beyond the fold-to-fold spread?**

The RMSE goes from 7.76 to 7.53. The gain is a bit larger than the fold spread of about 0.15. So `gene` and `cohort` help a little.

**2. Look at the fitted pipeline in the report. Which encoder did `TableVectorizer` pick for each string column? Does that choice match each column's cardinality from your EDA?**

`cohort` and `gene` use a categorical encoding because they have few values. `rater_id` uses a StringEncoder because it has 50 values. This matches the EDA.

## Step 6. DataOps

**1. Compare this report with step 5. The model is the same; are the scores the same? If not, explain the difference.**

The scores are almost the same, 7.54 and 7.53. It is the same model on the same data. The small gap comes from the folds.

**2. Which columns does `X_op` actually contain? Compare with the columns dropped in step 5. Do `Index` or `patient_id` show up in the feature importance? What would that mean?**

We removed `target`, `Index` and `patient_id` from `X_op`. If `Index` or `patient_id` appeared in the importance, the model would be memorising patients. It would then fail on new patients.

## Wrap-up

**1. Which single change (grouped CV, missing values kept, categoricals, a model change) gave the biggest improvement? Which gave none?**

The biggest gain came from HGBR with missing values kept, from 10.6 to 7.8. Categorical columns gave a small gain. Grouped CV gave no gain. It made the score more honest, not better.

**2. Pick the visits your best model gets most wrong (largest errors in the prediction-error plot). What do they have in common: missing `off`, long `time_since_intake_*`, a specific `cohort`, early or late disease?**

The worst visits often have no `off` score. They also have high true scores and a longer disease duration.

**3. Based on CONTEXT.md, which modelling problem (temporal progression, drug timing, missingness) have you not addressed yet? What feature would you build next to address it?**

We did not use the time progression of each patient. We did not use the drug timing well either. Next we would build per-patient features, like the patient's mean `off` and its trend with age.
