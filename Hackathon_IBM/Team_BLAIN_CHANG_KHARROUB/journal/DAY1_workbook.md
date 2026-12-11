# Day 1 workbook answers

## EDA

**1. How many visits and how many distinct patients are in train? In test? What is the typical number of visits per patient, and what is the most?**

Train has 44,590 visits from 5,576 patients. Test has 11,013 visits from 1,395 patients. A patient has about 8 visits on average. The median is 7 and the maximum is 12.

**2. Which three columns have the most missing values? What fraction of visits have no `off` score? No `on` score? Is there any visit where both are missing?**

The most missing columns are `time_since_intake_off` (79%), `time_since_intake_on` (46%) and `off` (42%). 42% of visits have no `off` score. 30% have no `on` score. No visit is missing both. Every visit has at least one of them.

**3. Look at the distribution of `target`. What range does it cover, compared with the theoretical 0–132 range of MDS-UPDRS? Is it skewed?**

`target` goes from 0 to 109.5. It never reaches the top of the 0 to 132 scale. The mean is 37.5 and the standard deviation is 16.5. The distribution is almost symmetric.

**4. Which columns look most associated with `target`? Is `off` (the measured score) a near copy of `target`, or clearly different? What about `on`?**

The most related columns are `off` (r = 0.87) and `on` (r = 0.67). Then come `age` and `ledd` (about 0.3). `off` is close to `target` but it is not a copy. On average it is 7.5 points away. `on` is about 22 points lower than `target` because the drug reduces the symptoms.

**5. Is `ledd` missing at random, or is it missing more often for some `cohort` values? What could that mean clinically?**

`ledd` is missing a bit more often in cohort B (43%) than in cohort A (36%). So it is not fully random. The two cohorts may record drug doses differently. Some patients in B may also not be treated yet.

**6. Which columns would you not feed to a model, and why?**

We would not use `Index` and `patient_id`. They are only IDs. The model could memorise patients instead of learning general rules. `target` must also be removed from the features.

## Dummy

**1. What is the dummy's RMSE? Compare it with the standard deviation of `target` from your EDA. Why are those two numbers so close?**

The dummy RMSE is 16.48. The standard deviation of `target` is 16.5. They are almost equal. A model that always predicts the mean has an error equal to the standard deviation.

**2. Look at the prediction-error plot (predicted vs. actual). Describe its shape. What would a perfect model look like on the same plot?**

The plot is a horizontal line. Every visit gets the same prediction (37.5). A perfect model would put all points on the diagonal, where predicted equals actual.

**3. Write the dummy RMSE somewhere visible. Every model from now on must beat it. By how much would a model need to beat it before you call the improvement real, rather than noise?**

Dummy RMSE is 16.48. A gain is real if it is clearly bigger than the variation between folds. With grouped CV this variation is about 0.15 to 0.35. So a gain smaller than about 0.5 could be noise.
