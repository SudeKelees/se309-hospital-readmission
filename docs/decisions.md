# SE309-06 Technical Decision Log (`docs/decisions.md`)

This file records binding technical and methodological decisions for the **SE309-06 Diabetes 30-Day Hospital Readmission Prediction** project, following the v2.3 Final Project Handbook.

---

## DEC-001 — Target Variable, `IDS_mapping.csv` Filter & `Not_Measured` Rule
- **Date:** 2026-12-10
- **Status:** Approved
- **Owner:** Team / Member 1 & Member 2
- **Decision:**
  - Binary target: `readmitted == "<30"` → `1` (positive class); `">30"` and `"NO"` → `0` (negative class).
  - Programmatically verify `discharge_disposition_id` codes in `data/IDS_mapping.csv` corresponding to *Expired* and *Hospice* encounters (`{11, 13, 14, 19, 20, 21}`) and exclude them prior to modeling (2,423 encounters removed; 99,343 eligible encounters retained).
  - Preserve informative missingness (MAR/MNAR) in `A1Cresult` and `max_glu_serum` as explicit `"Not_Measured"` categories (explicitly handling pandas' default `"None"` → `NaN` parsing) without complete-case row deletion.
  - Exclude identifier columns (`patient_nbr`, `encounter_id`) from feature matrix `X`; use `patient_nbr` exclusively as the grouping key (`groups`) for `StratifiedGroupKFold(n_splits=5)`.

---

## DEC-002 — Final Submission Format Update (18.12.2026 Announcement)
- **Date:** 2026-12-20
- **Status:** Approved
- **Owner:** All 5 Members
- **Decision:**
  - No separate PDF/Word report and no STIX submission slot; the project report consists of `README.md` plus rich Markdown narrative cells inside the executable `.ipynb` notebooks.
  - Presentation video (~10 minutes total, ~2 minutes per member) will be recorded in **English** as a code walkthrough (no PowerPoint slides required), uploaded to **Google Drive** with public/instructor viewing access, and linked in `README.md`.
  - Final deadline: **5 January 2027, 23:59** (GitHub repository + verified GitHub usernames in the shared Excel sheet).

---

## DEC-003 — Member 3 Shared Evaluation Contract, Pruning Setup & Base Model Comparison
- **Date:** 2026-12-20
- **Status:** Approved
- **Owner:** Member 3 (`@hayrunnisa-s`, Hayrunnisa Sarıkaya) — co-designed with Member 4 (`Yasemin Nisa Tek`)
- **Decision:**
  - **Shared Metrics Module (`src/evaluation.py`):** Centralize all binary classification metrics (`Accuracy`, `Sensitivity/Recall`, `Specificity`, `Precision/PPV`, `NNE = 1/PPV`, `F1`, `ROC-AUC`, `PR-AUC`, `Brier Score`, `O/E Calibration Ratio`, and `Net Benefit`) and leak-free CV evaluation (`evaluate_estimator_cv`) so Member 3 and Member 4 report directly comparable metrics on identical CV folds.
  - **Strict Patient-Grouped Split & Locked Test Set:** Use Fold 0 (~20%) of `StratifiedGroupKFold(n_splits=5)` as the strictly locked hold-out test set (`X_test_locked`, `y_test_locked`), never touched during Member 3 or Member 4 CV development. Use the remaining 4 outer folds (~80%) as explicit patient-grouped CV splits (`cv_splits`) with runtime zero-overlap assertions (`set(train_patients) & set(val_patients) == empty`).
  - **Leak-Free Preprocessing Inside Pipeline:** Cast nominal ID features (`admission_type_id`, `discharge_disposition_id`, `admission_source_id`) to strings, group rare categories with `OneHotEncoder(handle_unknown="ignore", min_frequency=0.005)` inside each training fold, and drop zero-variance columns (`examide`, `citoglipton`).
  - **Baseline & Tree Pruning Proof:**
    - Evaluate `DummyClassifier(strategy="most_frequent")` (ZeroR) to quantify the Accuracy Paradox (`88.61%` accuracy with `Sensitivity = 0.0000`, `F1 = 0.0000`, `NNE = inf`, `ROC-AUC = 0.5000`, `PR-AUC = 0.1139`).
    - Evaluate `DecisionTreeClassifier` at `max_depth = 3, 5, None` recording `get_n_leaves()` and **Train − CV Overfit Gap** (both `class_weight="balanced"` primary comparison and unweighted reference): unpruned trees expand to `10,678` leaves (`Train ROC-AUC = 1.0000`, `CV ROC-AUC = 0.5288`, Gap `+0.4712`), whereas pruning to `max_depth = 5` (`31.25` leaves) reaches `CV ROC-AUC = 0.6477` and `CV PR-AUC = 0.1926` with only `+0.0109` gap.
  - **Probabilistic & Ensemble Models:** Evaluate `ComplementNB` (`CV ROC-AUC = 0.6240`), `GaussianNB` (`CV ROC-AUC = 0.6342`, `CV PR-AUC = 0.1857`), and regularized `RandomForestClassifier` (`n_estimators=150`, `max_depth=12`, `min_samples_leaf=20`) in both `balanced` (`CV F1 = 0.2710`, `CV Sensitivity = 0.6026`, `CV NNE = 5.72`) and `default` unweighted (`CV ROC-AUC = 0.6663`, `CV PR-AUC = 0.2203`, `CV Brier = 0.0976`, `CV O/E = 1.0017`) configurations, plus 4-fold averaged Random Forest feature importances (`number_inpatient`, `discharge_disposition_id`, `diag_1`, `diag_3`, `number_emergency` as top 5 predictors).

---

## DEC-004 - Data Quality Assessment and Preprocessing Validation

- **Date:** 2026-12-31
- **Owner:** Member 1 (@tubatr)
- **Status:** Implemented and tested

### Data Quality Assessment

The dataset was assessed using six data quality dimensions:
Accuracy, Completeness, Consistency, Timeliness, Believability
and Interpretability.

- Preserve ICD-9 diagnosis codes and payer codes as strings.
- Validate encounter uniqueness and retain repeated patient visits.
- Keep incomplete records to avoid excessive information loss.
- Distinguish unmeasured laboratory tests from unknown values.
- Reserve learned transformations for training folds.

### Verified Dataset Results

| Measurement | Result |
|---|---:|
| Original encounters | 101,766 |
| Excluded encounters | 2,423 |
| Eligible encounters | 99,343 |
| Unique patients | 69,990 |
| Positive readmissions | 11,314 |
| Positive rate | 11.39% |
| Unmeasured A1C tests | 82,509 |
| Unmeasured glucose tests | 94,191 |

### Validation

All four preprocessing unit tests passed.
The preprocessing notebook was executed on the original UCI dataset.
The eligible encounter count matches the modeling notebook.

### Related Files

- src/preprocessing.py
- tests/test_preprocessing.py
- notebooks/01_eda_and_preprocessing.ipynb

