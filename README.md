# Predicting Which Vulnerabilities Will Be Exploited When NVD No Longer Scores Them

ESILV Machine Learning project 2026 · Group 01 · Vivien Motta, Steven Chang, Guillaume Blain, Maxime Houiller

NVD stopped scoring most new CVEs in 2026. We predict which CVEs will be exploited (added to CISA's KEV catalog within 365 days) using only information available on publication day, and compare with CVSS-based prioritisation and with EPSS. Full specification: [`report/PROJECT_SPECIFICATION.md`](report/PROJECT_SPECIFICATION.md) (PDF: `report/Project_Specification_Group_01.pdf`).

## Setup (Windows, VS Code)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python common.py          # first run downloads the data (~85 MB) into data/raw/
```

In VS Code, select the `.venv` interpreter as the notebook kernel.

## Structure

```
common.py            shared data loading, split, CV and metric: import it, never redefine them
publication_day.py   module 1: records as on publication day, FEATURES, make_preprocessor()
tests/               leakage tests (python tests/test_leakage.py)
requirements.txt     pinned versions
data/raw/            frozen data snapshot (NVD yearly feeds + KEV catalog + nvd_history/ change history)
notebooks/           one notebook per module (TD_4.ipynb = kick-off EDA)
report/              specification, final report (Report_Group_XX.pdf)
ai_governance/       CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## Conventions (everyone)

```python
import sys; sys.path.append("..")          # from a notebook inside notebooks/
from common import load_train, make_cv, METRIC, LEAKY_COLUMNS
from sklearn.model_selection import cross_val_score

train = load_train()                       # 2022-2023
X = train.drop(columns=["exploited"] + LEAKY_COLUMNS)
y = train["exploited"].astype(int)
scores = cross_val_score(pipe, X, y, groups=train["week"], cv=make_cv(), scoring=METRIC)
```

- **Features (from Week 2):** load the data with `load_train_pubday()` from `publication_day.py` (values as on publication day + 1), use `FEATURES` and put `make_preprocessor()` inside the pipeline. Run `notebooks/01_data.ipynb` once first.
- **Training period:** 2022-2023. **Test:** 2024-01-01 to 2025-11-17, through `load_test()`, used only once in Week 4.
- **CV:** always `make_cv()` with `groups=train["week"]`. **Metric:** always `METRIC` (average precision), never accuracy.
- **Columns:** never use the ones in `LEAKY_COLUMNS` as features.
- **Labels:** frozen at the KEV snapshot of 2026-11-17.
- **Changing a convention:** discuss it in the group first; then one person edits `common.py`.
- **Workflow:** one branch per module, then merge into `main` (`git checkout -b module-baseline`, for example).
