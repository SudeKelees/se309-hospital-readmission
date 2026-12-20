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

Open `notebooks/02_modeling_and_calibration.ipynb` or `notebooks/03_icd9_and_subgroup_analysis.ipynb` in Google Colab and select **Runtime → Run all**. The notebooks use `data/diabetic_data.csv` when available; notebook 03 includes a synthetic fallback for the ICD-9 and subgroup demonstration.

## Example output

The notebooks report model evaluation and calibration results, ICD-9 coverage, subgroup readmission rates, and prevalence-based PPV/NNE estimates.

## Data

| Dataset | Source | Size | Licence / terms of use |
|---|---|---:|---|
| Diabetes 130-US Hospitals for Years 1999–2008 | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999-2008) | ~100,000 records | Public / Open Source |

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
|   |-- 02_modeling_and_calibration.ipynb
|   `-- 03_icd9_and_subgroup_analysis.ipynb
|-- src/
|   |-- evaluation.py                        # Shared evaluation and validation support
|   `-- icd9_mapping.py                      # ICD-9 grouping and subgroup helpers
|-- tests/
|   `-- test_icd9_mapping.py
`-- weka/                                     # Weka models and result buffers, if used
```
## Who did what

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @tubatr (Member 1 - Data) | Clean `diabetic_data.csv` and `IDS_mapping.csv`; handle missingness with `Not_Measured`; assess six data quality dimensions; filter discharge codes. | Data cleaning and preprocessing |
| @ebruisik474-tech (Member 2 - Validation & EDA) | EDA, `patient_nbr` leakage checks, `StratifiedGroupKFold(n_splits=5)` grouped split, and shared evaluation support. | `src/evaluation.py` |
| @hayrunnisa-s (Member 3 - Baseline & Trees) | ZeroR, pruned and unpruned Decision Tree, Naive Bayes, Random Forest, and calibration workflow. | `notebooks/02_modeling_and_calibration.ipynb` |
| TBD (Yasemin Nisa Tek, Member 4 - Secondary Modeling & Reporting) | Secondary modeling, PR-AUC / calibration reporting alignment, and final review notes. | Modeling and reporting review |
| @SudeKelees (Member 5 - ICD-9 & Subgroups) | ICD-9 clinical grouping, subgroup `<30` readmission analysis, prevalence-to-PPV/NNE simulation, and CDS limitations. | `src/icd9_mapping.py`, `notebooks/03_icd9_and_subgroup_analysis.ipynb`, `tests/test_icd9_mapping.py` |

Every member commits their own work from their own GitHub account.
## External code, libraries and AI tools

| What | Used for | Where |
|---|---|---|
| scikit-learn | Model training and evaluation | `notebooks/02_modeling_and_calibration.ipynb` |
| pandas / numpy | Data manipulation and cleaning | Both analysis notebooks |
| AI assistant | Drafting README and structuring documentation | Repository documentation |

## Presentation video

English code-walkthrough video: add the shared Google Drive link here when available; all members should appear.
