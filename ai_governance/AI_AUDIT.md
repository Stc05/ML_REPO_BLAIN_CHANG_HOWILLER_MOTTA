# AI audit

At least one entry per member: a flaw in AI-generated code, why it happened, and how we fixed it.

## Maxime 1 – Missing EPSS scores set to 0

**Where:** `notebooks/04_evaluation.ipynb`, parts 3 and 4.

**Flaw:** CVEs without an EPSS score were given 0. That concerned 4,252 CVEs, including 19 exploited ones, so EPSS looked worse than it is. The AI also blamed the HTTP 422 error on a single refused CVE.

**Cause:** the code assumed the EPSS history is complete. In fact 22 days are missing, and some CVEs are only scored a few days after publication.

**Fix:** take the first score available up to 7 days after publication. Missing scores went from 4,252 (19 exploited) to 740 (4 exploited).

## Maxime 2 – Biased EPSS vs CVSS comparison

**Where:** `notebooks/04_evaluation.ipynb`, part 4.

**Flaw:** EPSS and CVSS were compared on all CVEs. But 98 of the 257 exploited CVEs were already in KEV on the day of their EPSS score, so EPSS could already "know" the answer.

**Cause:** taking the score on the day after publication is not enough. We also have to check that the label wasn't already public at that date.

**Fix:** we removed these 98 CVEs. Before, EPSS was significantly better than CVSS (+0.015, interval [+0.003, +0.036]). After, the difference is no longer significant (+0.011, interval [−0.0001, +0.038]). In notebook 06 we use the prediction day instead of the EPSS date, which can be up to 7 days later. That is why 96 CVEs are removed there instead of 98.

## Maxime 3 – Rule CVSS >= 7 compared at the wrong effort

**Where:** `notebooks/06_model_comparison.ipynb`, sections 5 to 7.

**Flaw:** the rule CVSS >= 7 was compared with the CVSS score at the top 5%. The summary said the rule was significantly worse, by 18.6 points. It was also written twice.

**Cause:** the rule only gives 0 or 1. It flags 24% of the CVEs, all with the same value. Its top 5% is just an arbitrary pick among them, so this number says nothing about the rule.

**Fix:** we compare the rule with the CVSS score at the rule's own effort, 24% of the CVEs. Both catch 41.0% of the exploited CVEs. So the rule is not worse than the score, it just stops much earlier. We added a note in the notebook and removed the second summary.

## Steven 1 – The NVD change history was assumed to be complete

**Where:** `publication_day.py` (`reconstruct`), `notebooks/01_data.ipynb`, sections 2 and 3.

**Flaw:** the AI rebuilt each CVE only by replaying the NVD change history up to publication day + 1. On the first run, 90.6% of the training CVEs had no CVSS at all on publication day, against 68.5% to 74.5% of the test CVEs *with* a score. Only 6.6% (2022) and 11.9% (2023) of the CVEs had any score on publication day. This would have created a fake difference between train and test.

**Cause:** the history does not contain what the CNA (the organisation that publishes the CVE) sent on publication day before the end of 2023: the "New CVE Received" event exists for 0% of the 2022 CVEs and 16.3% of the 2023 ones, against 100% from 2024. The AI wrote the code without checking this.

**Fix:** NVD values still come from the history (all NVD analyses are logged). The CNA's values come from the history when it has the publication state, otherwise from today's record, keeping only the CNA's own values (not NVD's, not CISA's). We checked this assumption on 2024-2025, where the history is complete: the CNA's score did not change after publication for 87.5% of the non-exploited and 88.2% of the exploited CVEs, so the error is small and does not depend on the label. After the fix, the share of CVEs with a score on publication day is 46.7% (2022), 59.9% (2023), 68.5% (2024), 74.5% (2025), and 46.2% of the training CVEs have no CVSS.

## Steven 2 – Source of the history values from 2025

**Where:** `publication_day.py` (`_replay`), `notebooks/01_data.ipynb`, section 2.

**Flaw:** replaying the whole history should give back today's NVD score. It did for 2022-2023 (100%), but only for 88.3% of the 2024 CVEs and 65.6% of the 2025 ones.

**Cause:** the code recognised NVD's values by their `NIST` prefix (`NIST AV:N/...`). From 2025 the NVD writes the values without any prefix (`AV:N/...`), so its scores were counted as the CNA's.

**Fix:** a value without prefix is attributed by the event that wrote it ("Initial Analysis" and "Reanalysis" are NVD, the others come from the CNA). The agreement with today's NVD score went up to 99.6% (2024) and 99.7% (2025). Two tests were added to `tests/test_leakage.py` for these two cases.

## Steven 3 – Today's description used as the publication-day text

**Where:** `publication_day.py` (`_replay`, `_apply`), found with `notebooks/03_gridsearch_ensemble.ipynb`.

**Flaw:** when the history had no initial text (90% of the training CVEs), the AI kept today's description, with the comment "a description is almost never edited". The tuned boosting model got an average precision about 3 times higher than the baseline, and removing `desc_len` cut it in half, which looked suspicious.

**Cause:** the claim was never checked. In the history, the description of 35% of the exploited training CVEs was edited after publication day + 1, against 13% of the others, and 87 of these 90 exploited CVEs were edited once they were already in KEV. Today's text can therefore contain information added because the CVE was exploited. The code also read "Evaluator Description" (an NVD note) as if it was the CVE text.

**Fix:** every later edit is logged with its old text, so the publication-day text is now the old text of the first edit made after the cutoff (today's text only if the CVE was never edited). We added the column `description_from` and a test (`test_description_edited_after_cutoff`). Effect on `desc_len`: boosting AP 0.124 → 0.117, within the fold spread, so the tree models' result holds; the main risk was for the text model of module 3, which reads the text itself.

## Guillaume 1 – Baseline trained on today's CVSS values

**Where:** `notebooks/02_baseline.ipynb`, parts 1 to 4.

**Flaw:** the AI built the baseline on the CVSS metrics of `load_train()` and did not say that these are the values of today, not of the publication day. In the training data, only 13 CVEs out of 53,113 have no CVSS. But on the publication day, NVD had often not scored the CVE yet: many scores were added days or weeks later. So the "missing" category is almost never seen in training, and the baseline may look better than it really is on publication day.

**Cause:** `load_train()` reads the current NVD records. The spec says that 52,205 of the 53,113 training records were edited after publication. Rebuilding the publication-day records is the job of module 1, and it is not finished yet. The AI used the table as it is and did not warn about this limit when it wrote the code.

**Fix:** we wrote this limitation in the notebook (part 1). We will run the notebook again on the publication-day records when module 1 (Steven) is ready. The pipeline does not change, only the input table.

## Guillaume 2 – Out-of-fold scores that did not mean the same thing in every fold

**Where:** `notebooks/07_automl.ipynb`, sections 1 to 3.

**Flaw:** the search space let the AutoML choose `class_weight="balanced"`. In outer fold 2 it was chosen. The mean predicted score of that fold was about 0.20, against about 0.004 in the other folds. On each fold alone the AutoML looked good (mean AP 0.117 over the 5 folds), but on all the out-of-fold scores together its average precision was only 0.028 [0.020, 0.042], below the baseline (0.035). The CVEs of fold 2 all went to the top of the list, whatever their real risk.

**Cause:** the AI copied the class weights from the grids of notebooks 02 and 03 without thinking about how the scores are used later: we put the 5 folds together into one ranking (results table, notebook 06), so the scores must be on the same scale in every fold. "Balanced" changes this scale, as we had already seen in the calibration check of notebook 02. The problem was only seen after the first run, because the AP per fold and the AP of the whole list were very different.

**Fix:** we removed the class weights from the search space (they stay at `None`) and wrote the reason in the notebook (section 1). After the fix, the AP on all the out-of-fold scores is 0.097 [0.053, 0.151] and the mean over folds 0.110, so the two numbers agree again. Notebook 03 also found that "balanced" never won.

## Vivien 1 – A text score that looked too good

**Where:** `notebooks/03_text_model.ipynb`, sections 2 to 4.

**Flaw:** the first TF-IDF + logistic regression gave an average precision of about 0.20, against 0.0337 for CVSS + publishing organisation and about 0.014 for the CVSS score. The code only reported this number. Three things could make it look better than it is: (1) the descriptions can state the answer ("Apple is aware of a report that this issue may have been actively exploited"): 76 descriptions say it in clear, 38 of them are in KEV; (2) the shared folds mix 2022 and 2023, so a product exploited in 2022 can help to predict 2023, while the real test (2024-2025) has new products; (3) 96 of the 257 exploited CVEs were already in KEV on the day after publication, so for them the "prediction" comes after the fact.

**Cause:** a cross-validation score was taken as the final word. The description is also the field where a CNA writes what it knows on publication day, and the strongest words of the model are product names (Apple, Zimbra, Confluence) and exploitation words ("actively", "exploited", "wild").

**Fix:** we added three checks on the training period only. Removing the exploitation phrases lowers the score from 0.203 to 0.167 (the product names are the main source). Training on 2022 only and evaluating on 2023 gives 0.149, against 0.015 for CVSS. Without the 96 zero-days, the score falls from 0.194 to 0.087: still far above CVSS, but about half of the score came from CVEs whose exploitation was already public. The notebook now reports both numbers, and the one without zero-days is the answer to our question.

## Vivien 2 – A cached table that would have kept the leaked descriptions

**Where:** `notebooks/03_text_model.ipynb`, first cell and section 3.

**Flaw:** the AI saved the output of `load_train_pubday()` in `data/cache/train_pubday.pkl` and reloaded this file on every later run, with the comment that "a description is almost never edited". When Steven fixed the publication-day descriptions (AI_AUDIT, Steven 3), the notebook would have kept reading the old table with today's descriptions, without any error. The out-of-fold scores were also saved with `np.save` in `data/cache/`, which is not committed and is not read by notebook 06, so the text model would never have reached the team comparison.

**Cause:** the cache only checked that the file exists, not that the data behind it is the same. The claim about descriptions was not checked: 35% of the exploited training CVEs had their description edited after publication. The AI also did not use the shared `save_predictions()` of `evaluation.py`.

**Fix:** the notebook now calls `load_train_pubday()` directly (it reads the frozen file of module 1 in a few seconds) and prints `description_from` (41,592 texts never edited, 6,051 old texts of a later edit, 5,470 from the history). The scores are saved with `save_predictions()` in `data/predictions/`. Effect of the fixed descriptions on the text model: 0.196 -> 0.194, so the model was not built on the later edits.
