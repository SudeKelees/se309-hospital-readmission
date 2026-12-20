from __future__ import annotations

import pandas as pd

ICD9_GROUP_COLS = ("diag_1", "diag_2", "diag_3")


def map_icd9_to_group(code: object) -> str:
    """Map an ICD-9 diagnosis code to a clinical super-category.

    Preserves missing and unmapped values explicitly so coverage audits remain
    transparent.
    """
    if code is None or pd.isna(code):
        return "Missing"

    raw = str(code).strip()
    if raw in {"", "?", "None", "nan", "NaN"}:
        return "Missing"

    upper = raw.upper()
    if upper.startswith(("E", "V")):
        return "External_Supplementary_EV"

    try:
        value = float(upper)
    except ValueError:
        return "Unmapped"

    if 390 <= value <= 459 or value == 785:
        return "Circulatory"
    if 460 <= value <= 519 or value == 786:
        return "Respiratory"
    if 520 <= value <= 579 or value == 787:
        return "Digestive"
    if 250 <= value < 251:
        return "Diabetes"
    if 800 <= value <= 999:
        return "Injury_Poisoning"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or value == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other_Clinical"


def add_icd9_groups(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ICD9_GROUP_COLS,
) -> pd.DataFrame:
    """Return a copy of df with `<col>_group` columns appended."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[f"{col}_group"] = out[col].map(map_icd9_to_group)
    return out


def summarize_icd9_coverage(
    df: pd.DataFrame,
    cols: tuple[str, ...] = ICD9_GROUP_COLS,
) -> pd.DataFrame:
    """Summarize mapped, missing, and unmapped counts/shares per ICD-9 column."""
    rows: list[dict[str, object]] = []
    total = len(df)
    for col in cols:
        group_col = f"{col}_group"
        series = df[group_col] if group_col in df.columns else df[col].map(map_icd9_to_group)
        missing = int((series == "Missing").sum())
        unmapped = int((series == "Unmapped").sum())
        mapped = int(total - missing - unmapped)
        rows.append(
            {
                "column": col,
                "total_rows": total,
                "mapped_rows": mapped,
                "mapped_pct": round(mapped / total * 100, 2) if total else 0.0,
                "missing_rows": missing,
                "unmapped_rows": unmapped,
            }
        )
    return pd.DataFrame(rows)


def compute_subgroup_readmission_rates(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "readmitted",
) -> pd.DataFrame:
    """Compute `<30` readmission counts and rates per demographic or clinical group."""
    work = df.copy()
    target = work[target_col]
    is_readmission_labels = (
        pd.api.types.is_string_dtype(target.dtype)
        or target.isin(["<30", ">30", "NO"]).any()
    )
    if is_readmission_labels:
        y = (target == "<30").astype(int)
    else:
        y = target.astype(int)

    work["_target_30d"] = y
    summary = (
        work.groupby(group_col, dropna=False)["_target_30d"]
        .agg(n_encounters="count", readmit_30d_count="sum", readmit_30d_rate="mean")
        .reset_index()
        .sort_values("readmit_30d_rate", ascending=False)
    )
    summary["readmit_30d_pct"] = (summary["readmit_30d_rate"] * 100).round(2)
    summary["nne_naive"] = summary["readmit_30d_rate"].apply(
        lambda r: round(1.0 / r, 2) if r > 0 else float("inf")
    )
    return summary


def simulate_prevalence_ppv_nne(
    sensitivity: float,
    specificity: float,
    prevalences: list[float],
) -> pd.DataFrame:
    """Show how PPV and NNE (1/PPV) shift across hospitals under fixed Se/Sp."""
    rows: list[dict[str, float]] = []
    for prev in prevalences:
        tp_rate = sensitivity * prev
        fp_rate = (1.0 - specificity) * (1.0 - prev)
        ppv = tp_rate / (tp_rate + fp_rate) if (tp_rate + fp_rate) > 0 else 0.0
        nne = (1.0 / ppv) if ppv > 0 else float("inf")
        rows.append(
            {
                "prevalence": prev,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "ppv": round(ppv, 4),
                "nne": round(nne, 2) if nne != float("inf") else float("inf"),
            }
        )
    return pd.DataFrame(rows)
