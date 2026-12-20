# Hospital Readmission (Diabetes 130-US Hospitals)

**Course:** SE309 AI and Data Science for Innovation in Health Science · Fall 2026–27
**Topic code:** SE309-06   ·   **Working as:** Group (5 members)

## Members

| Name | Student no. | GitHub username |
|---|---|---|
| Hayrunnisa Sarıkaya | 220201039 | @hayrunnisa-s |
| Sude Keleş | 220201047 | @SudeKelees |
| Yasemin Nisa Tek | 220201050 | @<username> |
| Hatice Tuba Türker | 220201802 | @tubatr |
| Ebru Işık | 230201806 | @ebruisik474-tech |

## What the project does

This project analyzes approximately 100,000 diabetic hospital encounters from the UCI dataset to predict 30-day hospital readmissions. It implements data cleaning, leak prevention, and classification models to identify key clinical risk factors. Additionally, ICD-9 diagnostic codes are categorized to provide deeper subgroup insights and support hospital strategy planning.

## How to install and run

### Python / Colab
1. Open `notebooks/project.ipynb` in Google Colab (**File → Open notebook → GitHub**, paste this repository's URL).
2. **Runtime → Run all.** The notebook downloads or loads the data itself; no other step is needed.

## Example output

*(Will be added during development)*

## Data

| Dataset | Source (link) | Size | Licence / terms of use |
|---|---|---|---|
| Diabetes 130-US Hospitals for Years 1999-2008 | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999-2008) | ~100,000 records | Public / Open Source |

> Only public or properly released data is used. No real patient records, and no identifiable health data uploaded to online tools.

A short **data note** (who, why, when/where, label, missingness, impossible values, timing, consent) is in the report and in Section 2 of the notebook.

## Folder structure

├── README.md
├── data/                 # .arff / .csv files (or a script that downloads them)
├── weka/                 # saved models (.model) and result buffers (.txt)
├── notebooks/
│   └── project.ipynb     # main notebook (from the course template)
├── reports/
│   ├── interim_report.pdf
│   └── final_report.pdf
└── video.md              # link to the presentation video


## Who did what

| Member | Main responsibilities | Main files / parts |
|---|---|---|
| @SudeKelees | ICD-9 clinical grouping, subgroup readmission analysis, and PPV/NNE prevalence analysis | `src/icd9_mapping.py`, `notebooks/03_icd9_and_subgroup_analysis.ipynb`, `tests/test_icd9_mapping.py` |
| @tubatr | Data cleaning and exploratory data analysis (EDA) | `notebooks/project.ipynb` (§4–§5) |
| @<username> | Model training, baseline setup, and evaluation metrics | `notebooks/project.ipynb` (§6–§7) |
| @<username> | 5-member extension: ICD-9 code categorization and subgroup analysis | `notebooks/project.ipynb` (Extension part 1) |
| @<username> | 5-member extension: Hospital policy memo and final report drafting | `reports/final_report.pdf`, `video.md` |

Every member commits their own work from their own GitHub account.

## External code, libraries and AI tools

| What | Used for | Where |
|---|---|---|
| scikit-learn | Model training and evaluation | notebook §6 |
| pandas / numpy | Data manipulation and cleaning | notebook §3–§5 |
| AI assistant | Drafting README and structuring documentation | repository setup |

## Reports and video

- Interim report (Week 10): [`reports/interim_report.pdf`](reports/interim_report.pdf)
- Final report: [`reports/final_report.pdf`](reports/final_report.pdf)
- Presentation video: <link — added at the final; every member appears>
