# Hospital Readmission (Diabetes 130-US Hospitals)

**Course:** SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27
**Topic code:** SE309-06 · **Working as:** Group (5 members)

## Members

| Name | Student no. | GitHub username |
|---|---:|---|
| Hayrunnisa Sarıkaya | 220201039 | @hayrunnisa-s |
| Sude Keleş | 220201047 | @SudeKelees |
| Yasemin Nisa Tek | 220201050 | TBD |
| Hatice Tuba Türker | 220201802 | @tubatr |
| Ebru Işık | 230201806 | @ebruisik474-tech |

## What the project does

This project analyzes approximately 100,000 diabetic hospital encounters from the UCI dataset to predict 30-day hospital readmissions. It implements data cleaning, leak prevention, and classification models to identify key clinical risk factors. ICD-9 diagnostic codes are also grouped for subgroup analysis and hospital policy discussion.

## How to install and run

### Python / Colab

Start with [01 - Data preparation](notebooks/01_eda_and_preprocessing.ipynb). Upload the notebook to Colab and select **Runtime > Run all**. It downloads the two UCI files if needed. For offline use, place `diabetic_data.csv` and `IDS_mapping.csv` in `data/` first.

To run the four preprocessing tests locally with Python and pandas, use this command from the repository root.

```bash
python -m unittest discover -s tests -p test_preprocessing.py -v
```

### Modeling and subgroup analysis

Open `notebooks/02_modeling_and_calibration.ipynb` or `notebooks/03_icd9_and_subgroup_analysis.ipynb` in Google Colab and select **Runtime → Run all**. The notebooks use `data/diabetic_data.csv` when available; notebook 03 includes a synthetic fallback for the ICD-9 and subgroup demonstration.

## Cohort and outcome

How well can information available at discharge predict a recorded readmission in fewer than 30 days? We coded `<30` as 1 and both `>30` and `NO` as 0.

| Measure before splitting | Count |
|---|---:|
| Original encounters | 101,766 |
| Death or hospice discharges excluded | 2,423 |
| Eligible encounters | 99,343 |
| Unique patients in the eligible cohort | 69,990 |
| Eligible encounters followed by early readmission | 11,314 (11.39%) |

The rate is per encounter. A patient can have several encounters, so we keep each patient's visits in the same fold. We exclude both identifiers and the original outcome from the predictors.

### Data quality and limitations

We verified codes 11, 13, 14, 19, 20 and 21 against the discharge section of `IDS_mapping.csv`. The code rejects duplicate encounter IDs and unknown outcomes. It reads diagnosis and payer codes as text.

Weight was missing in 96,218 encounters (96.85%). Requiring complete rows would leave at most 3,125 encounters. We kept incomplete records and distinguished unmeasured A1C (82,509) and glucose (94,191) tests from normal results using `Not_Measured`.

The data cover 1999-2008. Changes in hospital practices limit how well the results may transfer to current care. The project is for academic evaluation only. See [DEC-004](docs/decisions.md) and notebook 01 for the quality checks.

## Example output

The notebooks report model evaluation and calibration results, ICD-9 coverage, subgroup readmission rates, and prevalence-based PPV/NNE estimates.

### Member 3 Verified 4-Fold `StratifiedGroupKFold` CV Summary (80% Dev Set · 99,343 Eligible Encounters · 11.39% `<30` Rate)

| Model | Avg Leaves (`get_n_leaves`) | CV Accuracy | CV Sensitivity | CV PPV | CV NNE (1/PPV) | CV F1 | CV ROC-AUC | CV PR-AUC | CV Brier | CV O/E | Overfit Gap (ROC-AUC) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ZeroR (Most Frequent) | — | 0.8861 | 0.0000 | 0.0000 | ∞ | 0.0000 | 0.5000 | 0.1139 | 0.1139 | — | 0.0000 |
| Decision Tree (`max_depth=3`, balanced) | 8.0 | 0.6800 | 0.5013 | 0.1797 | 5.57 | 0.2632 | 0.6449 | 0.1855 | 0.2315 | 0.2405 | +0.0010 |
| Decision Tree (`max_depth=5`, balanced) | 31.3 | 0.6209 | 0.5927 | 0.1690 | 5.92 | 0.2626 | 0.6477 | 0.1926 | 0.2297 | 0.2429 | +0.0109 |
| Decision Tree (`max_depth=None`, balanced) | 10,678.0 | 0.7917 | 0.1885 | 0.1562 | 6.40 | 0.1708 | 0.5288 | 0.1220 | 0.2083 | 0.8296 | +0.4712 |
| Naive Bayes (`ComplementNB`) | — | 0.5793 | 0.6061 | 0.1551 | 6.45 | 0.2471 | 0.6240 | 0.1701 | 0.2433 | 0.2432 | +0.0124 |
| Naive Bayes (`GaussianNB`) | — | 0.6764 | 0.4846 | 0.1724 | 5.80 | 0.2543 | 0.6342 | 0.1857 | 0.2771 | 0.3458 | +0.0131 |
| Random Forest (`Balanced`, `depth=12`) | — | 0.6309 | 0.6026 | 0.1749 | 5.72 | 0.2710 | 0.6657 | 0.2121 | 0.2272 | 0.2404 | +0.0623 |
| Random Forest (`Default`, `depth=12`) | — | 0.8861 | 0.0000 | 0.0000 | ∞ | 0.0000 | 0.6663 | 0.2203 | 0.0976 | 1.0017 | +0.0590 |

*Note: Fold 0 (~20% of patients) remains strictly locked for Member 4's single final hold-out evaluation after model calibration and Net Benefit threshold locking.*

## Data

| Dataset | Source | Size | Licence / terms of use |
|---|---|---:|---|
| Diabetes 130-US Hospitals for Years 1999-2008 | [Clore, Cios, DeShazo & Strack (2014), UCI](https://doi.org/10.24432/C5230J) | 101,766 encounters | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Only public or properly released data is used. No identifiable health data is uploaded to online tools. A data note covering the dataset, label, missingness, impossible values, timing, and consent is documented in `notebooks/02_modeling_and_calibration.ipynb`.

## Submission rules

- Deadline: **5 January 2027, 23:59**.
- No separate PDF or STIX report is required. The report consists of this `README.md` and the Colab notebooks.
- The presentation is an English code-walkthrough video; no slides are required. Add the shared Google Drive video link when available.
- Every member must verify their GitHub account in the shared Excel sheet and submit work from their own account.

## Folder structure

```text
|-- README.md
|-- data/                                    # Dataset files, when present
|-- docs/
|   `-- decisions.md                         # SE309-06 technical decisions
|-- notebooks/
|   |-- 01_eda_and_preprocessing.ipynb
|   |-- 02_modeling_and_calibration.ipynb
|   `-- 03_icd9_and_subgroup_analysis.ipynb
|-- src/
|   |-- preprocessing.py                    # Cohort and target preparation
|   |-- evaluation.py                        # Shared evaluation and validation support
|   `-- icd9_mapping.py                      # ICD-9 grouping and subgroup helpers
|-- tests/
|   |-- test_preprocessing.py
|   |-- test_evaluation.py
|   `-- test_icd9_mapping.py
`-- weka/                                     # Weka models and result buffers, if used
```
## Who did what

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @tubatr (Member 1 - Data & README) | Verified discharge exclusions, derived the target, preserved unmeasured tests, tested preprocessing, assessed six data quality dimensions and documented results. | `src/preprocessing.py`, `tests/test_preprocessing.py`, notebook 01, DEC-004 and README |
| @ebruisik474-tech (Member 2 - EDA, Leakage & Video) | EDA, `patient_nbr` leakage checks, `StratifiedGroupKFold(n_splits=5)` grouped split, leak-free Pipeline, ~10-min English video coordination (Google Drive), and AI/external code disclosure. | EDA, leakage audit & presentation video |
| @hayrunnisa-s (Member 3 - Baseline & Trees) | Shared evaluation/CV module (PR-AUC, NNE, O/E, Net Benefit), ZeroR baseline, Decision Tree pruning & Overfit Gap (`depth=3, 5, None`), Naive Bayes (`ComplementNB`, `GaussianNB`), and Random Forest CV + feature importance. | `src/evaluation.py`, `tests/test_evaluation.py`, `notebooks/02_modeling_and_calibration.ipynb` (§§1–6), `docs/decisions.md` (DEC-003) |
| TBD (Yasemin Nisa Tek, Member 4 - Advanced Models, Calibration & Final Test) | Logistic Regression (odds ratios & patient feature push), scaled k-NN, Boosting, probability calibration (Brier + O/E), Net Benefit / Decision Curve (CV), and single locked hold-out test evaluation. | `notebooks/02_modeling_and_calibration.ipynb` (§7+) |
| @SudeKelees (Member 5 - ICD-9 & Subgroups) | ICD-9 clinical grouping, subgroup `<30` readmission analysis, prevalence-to-PPV/NNE simulation, and CDS limitations. | `src/icd9_mapping.py`, `notebooks/03_icd9_and_subgroup_analysis.ipynb`, `tests/test_icd9_mapping.py` |

Every member commits their own work from their own GitHub account.
## External code, libraries and AI tools

| What | Used for | Where |
|---|---|---|
| scikit-learn | Model training and evaluation | `notebooks/02_modeling_and_calibration.ipynb`, `src/evaluation.py` |
| pandas / numpy | Data manipulation and cleaning | Both analysis notebooks |
| matplotlib / seaborn | Pruning, feature importance, ROC/PR, and subgroup plots | Both analysis notebooks |
| ChatGPT (Member 1) | Assisted with drafting preprocessing code, tests, data quality notes and documentation | Notebook 01, preprocessing module, tests, DEC-004 and README |
| AI assistant | Code structuring, documentation drafting, and review checks | Repository documentation and helpers |

## Presentation video

English code-walkthrough video: add the shared Google Drive link here when available; all members should appear.
