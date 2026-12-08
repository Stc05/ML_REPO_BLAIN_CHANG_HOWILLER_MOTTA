# Contributions

| Module | Owner | Content |
| --- | --- | --- |
| 1. Data and leakage control | Steven Chang | Data loading, publication-day records, leakage tests, split |
| 2. Baseline and AutoML | Guillaume Blain | Baseline, calibration, AutoML pipeline |
| 3. Text model and ensemble | Vivien Motta | TF-IDF model, SecureBERT, stacking |
| 4. Evaluation and EPSS benchmark | Maxime Houiller | EPSS scores, evaluation functions, confidence intervals, drift check, final test (all AI-assisted, see PROMPT_LOG) |

## Work log

| Week | Member | Work |
| --- | --- | --- |
| 1 | All | Topic, specification, data download, first exploration |
| 1 | Maxime | Repository setup (structure, requirements, conventions) |
| 2 | Steven | Publication-day records from the NVD change history (`publication_day.py`, `notebooks/01_data.ipynb`), shared features and preprocessing, leakage tests (`tests/test_leakage.py`) |
| 2 | Maxime | EPSS scores on the day after publication (`notebooks/04_evaluation.ipynb`), shared evaluation functions (`evaluation.py`), fair EPSS vs CVSS comparison, 2022 vs 2023 drift check |
| 2 | Guillaume | Baseline (`notebooks/02_baseline.ipynb`): random ranking and rule CVSS ≥ 7, logistic regression on the 8 CVSS metrics (one-hot, "missing" category, class weights compared on the shared folds), calibration check (reliability curve, Brier score) |
| 3 | Steven | Grid search (nested CV grouped by week) and ensembles (soft voting, stacking) on publication-day data (`notebooks/03_gridsearch_ensemble.ipynb`, Lab 6 part II); fix of the publication-day descriptions (`publication_day.py`, new leakage test) |
| 3 | Maxime | Model comparison on publication-day data (`notebooks/06_model_comparison.ipynb`). Every method is tested on the same CVEs, with the same metric and a bootstrap by week, then against the baseline. It compares the references (random, CVSS ≥ 7, EPSS) and the 7 models that saved their predictions. Rehearsal of the final test (`notebooks/05_final_test.ipynb`, train 2022 / test 2023) with the 4 saved models. Faster bootstrap in `evaluation.py` (same results) |
| 3 | Vivien | Text model (`notebooks/03_text_model.ipynb`): TF-IDF + logistic regression on the shared folds, rerun on the fixed publication-day descriptions, checks (strongest words, exploitation phrases removed, train 2022 / test 2023, without the 96 zero-days), ensemble with the gradient boosting (soft voting, stacking); SecureBERT: timing on Colab T4 (`notebooks/03b_securebert_timing.ipynb`) and frozen embeddings + logistic regression (`notebooks/03c_securebert_embeddings.ipynb`); out-of-fold predictions saved for module 4 |
| 3 | Guillaume | AutoML pipeline (`notebooks/07_automl.ipynb`): random search over the whole pipeline (feature selection: none, filter, L1 or RFE; model: logistic regression, random forest or gradient boosting; their hyperparameters), nested CV grouped by week, comparison with the baseline (paired bootstrap), final configuration for the week 4 test; baseline (default logistic regression on all publication-day features, as chosen by the group) and AutoML saved with `save_predictions()` and `save_model()` for module 4 |
