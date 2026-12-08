# Prompt log

At least one entry per member. Each entry shows the first prompt, what went wrong, and the constraints we added.

## Maxime – EPSS benchmark (module 4, week 2)

AI-assisted. Prompts in French, translated here.

**First prompt:** "Download the EPSS scores for our CVEs and compare EPSS with CVSS."

**What went wrong:** the code crashed on HTTP 422, gave 0 to CVEs without a score, sent too many requests at once (HTTP 429), and compared EPSS and CVSS on CVEs that EPSS already knew were exploited.

**Constraints we added:**
```
Data: load_train() from common.py (53,113 CVEs, 2022-2023, 0.48% exploited).
No leakage: EPSS score from the day after publication, never today's score.
Never use load_test(). Remove CVEs already in KEV on the day of their EPSS score.
If no score on day +1, take the first one up to day +7. One request at a time.
Output: average precision with a bootstrap interval by week, catch rate at 1% and 5%.
```

**Result:** we kept the day-after-publication rule and the bootstrap by week, and changed the download and the comparison (see AI_AUDIT).

## Maxime – Model comparison and final test (module 4, week 3)

AI-assisted. Prompts in French, translated here.

**First prompt:** "Compare all our models with EPSS and CVSS on the publication-day data."

**What went wrong:** the rule CVSS >= 7 was compared with the other methods at the top 5%, so it looked much worse than the CVSS score (see AI_AUDIT, Maxime 3).

**Constraints we added:**
```
Use load_train_pubday() and never load_test() before the final run.
Same CVEs, average precision and a bootstrap by week for every method.
Remove the CVEs already in KEV on the prediction day.
Only out-of-fold predictions saved with save_predictions(), checked to contain training CVEs only.
Each model against the baseline with a paired bootstrap. If the interval contains 0, no difference.
```

**Result:** notebook 06 compares the 7 saved models with the references. Notebook 05 runs the final test with the 4 saved models. The bootstrap was made faster, with the same results. The summary and the error analysis of the final test were drafted with AI help, then checked against the numbers of the notebook.

## Steven – Publication-day records and leakage tests (module 1, week 2)

Tool: Claude Code, in French (translated here).

**First prompt:** "Help me implement my part (module 1) and give me the steps to follow: don't make it complicated, work step by step, and don't push anything without my approval."

**What went wrong:** the parsing of the history values was written without seeing the API output first, and checking section 2 (replaying the whole history to get back today's file) along with the share of CVEs with a score per year showed two problems (see AI_AUDIT, Steven 1 and 2). Without explicit instructions to inspect the raw data first, the AI would have changed the code before finding the underlying cause.

**Constraints we added:**

    Data: build_table() / load_train() from common.py, NVD files are today's version of each record.
    No leakage: every feature must be the value known on publication day + 1 (same rule as EPSS),
    rebuilt from the NVD change history API, never from today's record.
    Never use load_test() for any choice. Never use the columns in LEAKY_COLUMNS.
    Preprocessing must be a pipeline step (fitted on the training folds only), missing values kept
    as a category (they are not missing at random). Add tests that fail if a value comes from after the cutoff.
    Work step by step: explain the steps to implement first, write the code, and wait before running or pushing.
    Output: one frozen file for the whole team + loaders and a shared preprocessor.

**Result:** `publication_day.py`, `notebooks/01_data.ipynb`, `tests/test_leakage.py`. After checking section 2 and the yearly score coverage, we asked the AI to find the cause in the data before changing the code, keep the NVD values from the history, and measure the assumption it adds (CNA values taken from today's record for 2022–2023) on the years where the history is complete.

## Steven – Grid search and ensembles (Lab 6 part II, week 3)

Tool: Claude Code, in French (translated here).

**First prompt:** "I need help to implement the grid search and the ensembles of Lab 6 on our project—lay out the steps first and keep it simple."

**What went wrong:** on the first run, the ensembles were about 3 times better than the baseline. Before believing it, we asked for an ablation (remove one feature at a time): `desc_len` alone explained half of the gain, which revealed the description leak in the publication-day table (see AI_AUDIT, Steven 3).

**Constraints we added:**

    Data: load_train_pubday(), FEATURES and make_preprocessor() from publication_day.py (inside the pipeline).
    Never use load_test(). Same folds (make_cv(), groups = publication week) and same metric (METRIC) as the team.
    Hyperparameters chosen inside each outer fold only (nested CV), inner folds and stacking folds also grouped by week.
    Evaluation with evaluation.py (results_table, compare_models), not new metric code.
    Before trusting a high score: run a one-feature-at-a-time ablation to check for hidden leakage.
    Report inference time, model size and interpretability, as asked in Lab 6.
    Work step by step and do not push anything without my approval.

**Result:** `notebooks/03_gridsearch_ensemble.ipynb`. After the module 1 description fix, we ran the notebook again on the corrected data and saved the out-of-fold predictions and trained models (`save_predictions()`, `save_model()`) for the module 4 comparison.

## Guillaume – Baseline (module 2, week 2)

Tool: Claude, in French (translated here).

**First prompt:** "Do a logistic regression on the CVSS scores, with a random ranking and the rule 'patch everything from 7', and check the calibration."

**What went wrong:** the text of the notebook was too complex for our level, and the choices (encoding, missing values, class weights) were not justified with numbers. The AI also used today's CVSS values without saying that they may not be the values of the publication day.

**Constraints we added:**
```
Data: load_train() from common.py (53,113 CVEs, 2022-2023, 0.48% exploited).
Same folds and metric as everyone: make_cv() with groups=week, METRIC (average precision).
Never use load_test(). Imputer, encoder and model inside one pipeline (no leakage between folds).
Compare class_weight=None and "balanced" on the same folds, and check the calibration out-of-fold.
Output: mean AP and std over the 5 folds, reliability curve, Brier score against a naive model.
Simple code with a few comments, notebook text in simple English (B1/B2).
```

**Result:** we kept the pipeline (missing category, one-hot, logistic regression) and chose `class_weight=None` from the calibration results. We added the publication-day limit to the notebook (see AI_AUDIT).

## Guillaume – AutoML pipeline (module 2, week 3)

Tool: Claude Code, in French (translated here).

**First prompt:** "I need help to build the AutoML pipeline of module 2."

**What went wrong:** the first version let the search choose `class_weight="balanced"`. In one outer fold it was chosen, the scores of that fold became about 50 times higher than in the other folds, and the average precision on all out-of-fold scores fell to 0.028, below the baseline (see AI_AUDIT, Guillaume 2). The AI also had to decide which baseline to save as `baseline_logistic`: the specification says CVSS metrics only, notebook 03 uses all the features.

**Constraints we added (from the README, the specification and the other entries of this log):**
```
Data: load_train_pubday(), FEATURES and make_preprocessor() from publication_day.py (inside the pipeline).
Never use load_test(). Same folds (make_cv(), groups = week) and metric (METRIC) as the team.
Only scikit-learn: no new library in requirements.txt.
The search chooses feature selection (none, filter, L1, RFE, as in Lab 4), the model and its hyperparameters.
Nested CV: the pipeline is chosen inside each outer fold only, inner folds also grouped by week.
Do not redo Steven's grid search: compare with his numbers instead.
Evaluation with evaluation.py (results_table, compare_models). Save with save_predictions() and save_model().
Work step by step: explain each part in French first, then write it and run it, then wait.
Simple code with a few comments, notebook text in simple English (B1/B2). Do not commit.
```

**Result:** `notebooks/07_automl.ipynb`. Without class weights, the AutoML gets 0.097 [0.053, 0.151] against 0.035 for the baseline (significant), but not more than the grid search of notebook 03 (boosting 0.098). Feature selection almost never wins. For `baseline_logistic`, we chose as a group the default logistic regression on all the publication-day features, the same baseline as in all our comparisons.

## Vivien – Text model (module 3, week 3)

Tool: Claude, in French (translated here).

**First prompt:** "Do all my part (module 3): a first simple model on the descriptions with TF-IDF and logistic regression, then test on Colab how long SecureBERT takes on 2,000 descriptions. Here is the repository."

**What went wrong:** the first run of TF-IDF + logistic regression gave an average precision of about 0.19-0.20, about 6 times the week 1 check of CVSS + publishing organisation (0.0337). A score this high is a warning, not a result. Nothing told the AI to look for the cause, and the shared folds mix 2022 and 2023, so they can flatter a model that learns product names. The Colab test could not be run by the AI (no GPU, no access to Hugging Face), so it only prepared the notebook.

**Constraints we added:**
```
Data: load_train_pubday() from publication_day.py (53,113 CVEs, 2022-2023, 0.48% exploited), description as on publication day.
Same folds and metric as everyone: make_cv() with groups=week, METRIC (average precision). Never use load_test().
Vectorizer and model inside one pipeline (vocabulary learned on the training folds only).
Compare class_weight=None and "balanced" and a few C values on the same folds; report the std between folds.
Before trusting a high score: look at the strongest words, remove the phrases that state an exploitation
("actively exploited", "in the wild"...), and train on 2022 / evaluate on 2023.
Reuse evaluation.py (bootstrap_ci, catch_rate, compare_models). Save the out-of-fold probabilities for the stacking.
SecureBERT: do not run anything we cannot check; write a Colab notebook that measures the time on 2,000 descriptions
and extrapolates to the whole project, for fine-tuning and for frozen embeddings.
Simple code with a few comments, notebook text in simple English (B1/B2).
```

**Result:** `notebooks/03_text_model.ipynb` (TF-IDF words + pairs, `C=10`, `class_weight=None`) and `notebooks/03b_securebert_timing.ipynb` (run on Colab T4: fine-tuning about 2.1 h, frozen embeddings about 5 min). We kept the model but wrote the limits in the notebook (see AI_AUDIT, Vivien 1).

## Vivien – Rerun on the fixed descriptions, ensemble and SecureBERT (module 3, week 3)

Tool: Claude Code, in French (translated here).

**First prompt:** "Make a new branch week_3 in which you do everything I haven't done."

**What went wrong:** the request gives no constraint. Left alone, the AI could have reused the week 3 notebook as it was: it read the data from a private cache file made before Steven's description fix, and saved its predictions where module 4 never looks (see AI_AUDIT, Vivien 2).

**Constraints we added (from the README, the specification and the other entries of this log):**
```
Data: load_train_pubday() directly, no cache of the table (the descriptions changed with the module 1 fix).
Same folds (make_cv(), groups = week) and metric (METRIC). Never use load_test().
Every fitted step inside a pipeline. Ensemble: Steven's gradient boosting (final settings of 03_gridsearch_ensemble)
+ the text model, soft voting and stacking with inner folds grouped by week, same loop as Steven's.
Save every out-of-fold score with save_predictions() so notebook 06 compares it.
Check the score without the 96 CVEs already in KEV on publication day + 1 (same rule as module 4).
SecureBERT: frozen embeddings + logistic regression (option B of 03b), pinned model revision, runs on CPU.
Pinned versions in requirements.txt. Do not push: I review and push the branch myself.
```

**What I checked / changed after running it:** the text score barely moved after the description fix (0.196 -> 0.194), but without the zero-days it falls to 0.087 (see AI_AUDIT, Vivien 1). The ensembles with the boosting are not proven better than the text model alone. SecureBERT (frozen, 70 min on CPU) gets the same score as TF-IDF (0.192 vs 0.194, difference not significant), so we keep TF-IDF for the final test.
