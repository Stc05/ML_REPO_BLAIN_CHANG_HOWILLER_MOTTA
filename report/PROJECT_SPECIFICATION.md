# Machine Learning project specification

**Group 01 · Vivien Motta, Steven Chang, Guillaume Blain, Maxime Houiller · ESILV, Cloud Computing & Cybersecurity major**

## 1. Project Title

- **Project title:** Predicting Which Vulnerabilities Will Be Exploited When NVD No Longer Scores Them

## 2. Team Members

- **Names:** Vivien Motta, Steven Chang, Guillaume Blain, Maxime Houiller
- **Initial responsibilities:** We split the pipeline into four modules, one per person. Steven owns the data (merging the sources, rebuilding each CVE as it was on publication day, the split). Guillaume does the literature review, the baseline and the AutoML pipeline. Vivien works on the text model and the ensemble. Maxime handles the evaluation and the EPSS benchmark. Roles may change a bit later.

## 3. Context and Motivation

- **Application context:** Vulnerability management, in cybersecurity. Every security flaw gets a CVE identifier, and security teams have to decide which ones to patch first. Most of them use the CVSS severity score published by the US National Vulnerability Database (NVD).
- **Motivation:** Very few CVEs are actually exploited: only about 1% of the "critical" CVEs from 2022–2023 were exploited within a year, so patching by severity wastes a lot of effort. On top of that, NVD scores fewer and fewer CVEs: in our snapshot, 92.8% of the CVEs published in 2023 had an NVD score, against 58.2% in 2024, 34.9% in 2025 and only 14.8% in 2026. EPSS, the industry model, relies on data most teams don't have. We want to see how far a model can go with only what is known on publication day.
- **Intended user or decision context:** A security team that has to choose which new CVEs to patch first. Our result tells them how many exploited CVEs they catch for a given effort, compared with "patch everything critical" and with EPSS.

## 4. Problem Statement

- **Problem:** The CVSS score is a weak signal for predicting exploitation, and it is now missing for most new CVEs.
- **Main question:** For CVEs published in 2024–2025, when most of them have no NVD score, can a model that only uses information available on publication day rank CVEs by their risk of being exploited within a year better than CVSS, and how close does it get to EPSS?
- **Scope or boundary:** CVEs published from 2022 onward, with only features known on publication day (listed in section 7). No exploit code, social media or honeypot data, and no field edited after publication. Our label only covers confirmed exploitation, as listed by CISA.

## 5. Project Objectives

- **Objective 1 and completion evidence:** A clean dataset, one row per CVE as it was on publication day, labelled with KEV. Done when it is frozen in the repository and a test checks that no feature comes from after publication.
- **Objective 2 and completion evidence:** Models built step by step: baseline, AutoML pipeline, Transformer on the descriptions, stacking ensemble. Done when each has a cross-validation score on the same folds and metric as the baseline.
- **Objective 3 and completion evidence:** One evaluation on the 2024–2025 test period. Done when one table gives the average precision of each model, of CVSS and of EPSS, with 95% confidence intervals, also split by CVEs with and without an NVD score.

## 6. Dataset Description

- **Dataset name and direct link:** We merge three public sources on the CVE identifier.
  - NVD CVE records: [NVD API 2.0](https://nvd.nist.gov/developers/vulnerabilities), downloaded as yearly files from the [fkie-cad/nvd-json-data-feeds](https://github.com/fkie-cad/nvd-json-data-feeds) mirror. The CVE Change History API gives the past versions of each record.
  - Label: [CISA Known Exploited Vulnerabilities (KEV)](https://www.cisa.gov/known-exploited-vulnerabilities-catalog), from [cisagov/kev-data](https://github.com/cisagov/kev-data), with about 1,780 confirmed exploited CVEs.
  - Benchmark: [EPSS daily scores](https://www.first.org/epss/data_stats) from FIRST, available since April 2021.
- **Source:** NIST (NVD), CISA (KEV), FIRST (EPSS). Main references: the EPSS papers by Jacobs et al. (2021, 2023) and *Expected Exploitability* by Suciu et al. (USENIX Security 2022).
- **Unit of observation and approximate size:** One row is one CVE. Our snapshot (17 November 2026) has 289,168 CVEs from 2019 to 2026. After the filters of section 9, we keep 53,113 CVEs for training (2022–2023, 257 exploited) and 80,977 for testing (2024 to November 2025, 314 exploited).
- **Features, data types, and target/output:** Text (description), categorical (CWE, eight CVSS v3 metrics, publishing organisation, vendor, product), numerical (CVSS base score, description length) and dates. The target is 1 if the CVE was added to KEV at most 365 days after publication.
- **Suitability and known limitations:** These are the data a security team really has. Our first exploration (TD_4 notebook, Part II) showed the difficulties: only 0.48% positives in training, missing values that depend on time and are even linked to the target in 2024–2025, records edited after publication (52,205 of the 53,113 training CVEs), and batches of CVEs with nearly identical descriptions. The label is also imperfect, since a CVE missing from KEV may still have been exploited.
- **Access, license, or collection feasibility:** All the sources are free and need no account. KEV is public domain (CC0) and NVD only asks for an attribution notice. We downloaded NVD and KEV, and we tested the EPSS API on all 2022–2023 CVEs: 22 days are missing from the EPSS history (8% of the CVEs), so for those we will take the next available day. We still have to check the EPSS terms of use and whether the change history API can rebuild all the records.

## 7. Machine Learning Task

- **Task:** Supervised binary classification, used to rank CVEs from the most to the least likely to be exploited.
- **Inputs:** The publication-day fields of section 6, with a "missing" indicator for CVSS. References, their tags and the record status are excluded, since they are edited later.
- **Target or expected output:** For each CVE, the probability of being added to KEV within 365 days.
- **Measurable goal:** The gap in average precision between our best model and the CVSS ranking, and between our best model and EPSS, on the 2024–2025 test period, with 95% confidence intervals. If we clearly beat CVSS, publication-day information can make up for the missing scores; if EPSS stays far ahead, its extra data really matters.

## 8. Baseline Strategy

- **Baseline algorithm:** A logistic regression on the one-hot encoded CVSS metrics, keeping "missing" as its own category. It is basically "patch by severity" turned into a model. We also report a random ranking and the rule "patch every CVE with a CVSS of 7 or more".
- **Why it is appropriate:** It reproduces what many teams do today, it is quick and easy to reproduce, and its probabilities can be calibrated.
- **How it will be compared with later approaches:** Same features, folds, metric and final test for every model. We plan random forest, gradient boosting, feature selection (filter, RFE, L1, as in Lab 4), SecureBERT on the descriptions (Aghaei et al., 2022) and a stacking ensemble. A model is kept only if it beats the baseline by more than the spread across folds.

## 9. Evaluation Strategy

- **Split or validation plan:** By time, never at random: train on 2022–2023, test on January 2024 to November 2025. We drop CVEs before 2022 (KEV only started in November 2021 and older CVEs were added later in bulk) and CVEs less than a year old (incomplete label). In training, we use StratifiedGroupKFold (5 folds, grouped by publication week) so that a batch of CVEs never ends up on both sides. The test period is also when NVD scores disappear, so it measures a real covariate shift.
- **Metrics:** Our main metric is the average precision (the area under the precision-recall curve), because accuracy means nothing with 0.5% positives. We also measure the share of exploited CVEs caught when patching the top 1% or 5%, and the Brier score for calibration. All results come with a 95% bootstrap confidence interval, resampling whole weeks, and we compare two models with a paired bootstrap on the same CVEs. For EPSS, we always take the score from the day after publication, never today's score, which already knows if the CVE was exploited.
- **Fit boundary:** Everything that learns from the data (imputation, encoders, TF-IDF vocabulary, scaling, feature selection, resampling, hyperparameters, Transformer fine-tuning) is fitted on the training folds only, inside a pipeline. The test period is used once, at the very end.
- **Evaluation limitations:** With few positives (257 and 314), the intervals will be wide. Some negatives are probably exploited CVEs that KEV doesn't list, and an imperfect rebuilding of the records could leave a leak. EPSS uses data we don't have, so it is an upper reference more than a direct competitor.

## 10. Initial Work Plan

- **First tasks and order:**

| Week | Task | Owner |
| --- | --- | --- |
| 1 | Data download, first exploration, feasibility check, literature review | All, Guillaume |
| 2 | Publication-day records and leakage tests / EPSS scores / baseline | Steven / Maxime / Guillaume |
| 3 | AutoML pipeline / text model and ensemble / confidence intervals | Guillaume, Steven / Vivien / Maxime |
| 4 | Final test, error analysis, report and presentation | All |

- **Week 1 feasibility check:** Done: the data is free, training has 257 positives, and in cross-validation a logistic regression gets an average precision of 0.0096 with CVSS alone and 0.0337 with the publishing organisation added, against 0.0048 for random. These are rough numbers on today's records. We still need to confirm that records can be rebuilt as they were on publication day; if not, we will only keep the fields that can't change.
- **Open questions:** Can the change history API rebuild the CVSS score and CWE of publication day? Is the publishing organisation a real signal or just a sign of which vendors attackers like? Is the free Colab GPU enough for SecureBERT?
