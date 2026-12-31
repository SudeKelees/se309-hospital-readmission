"""SE309-06: deterministic encounter preparation, before patient-level splitting."""
import csv
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
LABS = ["A1Cresult", "max_glu_serum"]
LABELS = {"<30": 1, ">30": 0, "NO": 0}


def get_data(folder="data"):
    """Use existing files or download the two public CSVs from UCI."""
    folder = Path(folder)
    paths = [folder / name for name in ("diabetic_data.csv", "IDS_mapping.csv")]
    if not all(p.is_file() for p in paths):
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            archive = io.BytesIO(response.read())
        with ZipFile(archive) as z:
            for path in paths:
                if not path.exists():
                    member, = [n for n in z.namelist() if Path(n).name == path.name]
                    path.write_bytes(z.read(member))
    return paths


def exclusion_codes(mapping):
    # IDs recur across three sections. Only use the discharge section.
    active = False
    codes = {}
    with open(mapping, encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if not row or not row[0].strip():
                continue
            key = row[0].strip()
            if not key.isdigit():
                active = key == "discharge_disposition_id"
            elif active:
                label = ",".join(row[1:]).strip()
                if label.lower().startswith(("expired", "hospice")):
                    codes[int(key)] = label
    if set(codes) != {11, 13, 14, 19, 20, 21}:
        raise ValueError(f"Review discharge mapping before continuing: {codes}")
    return codes


def prepare(data_path, mapping_path):
    codes = exclusion_codes(mapping_path)
    # Preserve literal 'None' in lab columns. Keep ICD-9 codes as strings.
    df = pd.read_csv(data_path, keep_default_na=False, na_values=["?", ""],
                     dtype=dict.fromkeys(["payer_code", "diag_1", "diag_2", "diag_3"], "string"))
    if df[["encounter_id", "patient_nbr", "discharge_disposition_id"]].isna().any().any():
        raise ValueError("Missing encounter, patient or disposition ID")
    if not df.encounter_id.is_unique:
        raise ValueError("Repeated encounter ID: inspect source before removing records")
    if not df.readmitted.isin(LABELS).all():
        raise ValueError("Unknown or missing readmission label")
    remove = pd.to_numeric(df.discharge_disposition_id, errors="raise").isin(codes)
    clean = df.loc[~remove].copy().reset_index(drop=True)
    if clean.empty:
        raise ValueError("No eligible encounters")
    for col in LABS:
        clean[col] = clean[col].replace("None", "Not_Measured")
    # Remove the source label so it cannot become a predictor.
    clean["target"] = clean.pop("readmitted").map(LABELS).astype("int8")
    audit = {"raw_rows": len(df), "excluded": int(remove.sum()), "kept": len(clean),
             "patients": clean.patient_nbr.nunique(), "excluded_codes": codes,
             "positive": int(clean.target.sum()), "positive_rate": float(clean.target.mean()),
             "not_measured": {c: int(clean[c].eq("Not_Measured").sum()) for c in LABS},
             "missing": clean.isna().sum().to_dict()}
    return clean, audit


def split_inputs(clean):
    # Patient IDs are for grouping only. Ebru fits transformations inside CV.
    X = clean.drop(columns=["patient_nbr", "encounter_id", "target"])
    return X, clean["target"], clean["patient_nbr"]
