from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    CELL2CELL_RAW_FILENAME,
    DATA_RAW_DIR,
    DATASET_CELL2CELL,
    DATASET_IBM,
    DOCS_DIR,
    IBM_RAW_FILENAME,
    METRICS_DIR,
)
from src.common.io_utils import write_json


def _profile_column(series: pd.Series) -> dict[str, Any]:
    n_total = len(series)
    n_missing = int(series.isna().sum())

    blank_count = 0
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        stripped = series.dropna().astype(str).str.strip()
        blank_count = int((stripped == "").sum())

    effective_missing = n_missing + blank_count
    missing_pct = round(100.0 * effective_missing / max(n_total, 1), 3)

    info: dict[str, Any] = {
        "column": str(series.name),
        "raw_dtype": str(series.dtype),
        "non_null_count": int(n_total - effective_missing),
        "missing_or_blank_count": effective_missing,
        "missing_pct": missing_pct,
        "unique_count": int(series.nunique(dropna=True)),
    }

    if pd.api.types.is_numeric_dtype(series) and series.dtype != bool:
        valid = series.dropna()
        if not valid.empty:
            info["kind"] = "numeric"
            info["min"] = float(valid.min())
            info["median"] = float(valid.median())
            info["mean"] = float(valid.mean())
            info["std"] = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
            info["max"] = float(valid.max())
        else:
            info["kind"] = "numeric_empty"
    else:
        info["kind"] = "categorical_or_text"
        vc = series.fillna("<NA>").astype(str).value_counts().head(10)
        info["top_values"] = {str(k): int(v) for k, v in vc.items()}

    return info


def profile_dataframe(df: pd.DataFrame, dataset_name: str) -> dict[str, Any]:
    columns_profile = [_profile_column(df[col]) for col in df.columns]
    return {
        "dataset": dataset_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_profiles": columns_profile,
    }


def _build_data_dictionary_md(
    ibm_profile: dict[str, Any],
    c2c_profile: dict[str, Any],
) -> str:
    lines = [
        "# Data Dictionary — IBM Telco & Cell2Cell Datasets",
        "",
        "Generated automatically from untouched raw CSV files in `data/raw/`.",
        "",
        f"- **IBM Telco Customer Churn**: {ibm_profile['rows']:,} rows × {ibm_profile['columns']} columns (duplicate rows: {ibm_profile['duplicate_rows']})",
        f"- **Cell2Cell Telecom Churn**: {c2c_profile['rows']:,} rows × {c2c_profile['columns']} columns (duplicate rows: {c2c_profile['duplicate_rows']})",
        "",
    ]

    for title, prof in [
        ("1. IBM Telco Customer Churn (`ibm_telco_churn.csv`)", ibm_profile),
        ("2. Cell2Cell Telecom Churn (`cell2cell_churn.csv`)", c2c_profile),
    ]:
        lines.extend([
            f"## {title}",
            "",
            "| Column | Raw Dtype | Kind | Missing / Blank | Missing % | Unique | Summary / Top Values |",
            "|---|---|---|---:|---:|---:|---|",
        ])
        for col in prof["column_profiles"]:
            if col["kind"] == "numeric":
                summary = f"min={col['min']:.2f}, med={col['median']:.2f}, mean={col['mean']:.2f}, max={col['max']:.2f}"
            elif "top_values" in col:
                top_items = list(col["top_values"].items())[:4]
                summary = "; ".join(f"{k} ({v})" for k, v in top_items)
            else:
                summary = "-"
            lines.append(
                f"| `{col['column']}` | `{col['raw_dtype']}` | {col['kind']} | "
                f"{col['missing_or_blank_count']} | {col['missing_pct']:.2f}% | "
                f"{col['unique_count']} | {summary} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_profiling(
    ibm_path: Path | None = None,
    c2c_path: Path | None = None,
) -> dict[str, Any]:
    ibm_file = ibm_path or (DATA_RAW_DIR / IBM_RAW_FILENAME)
    c2c_file = c2c_path or (DATA_RAW_DIR / CELL2CELL_RAW_FILENAME)

    ibm_df = pd.read_csv(ibm_file)
    c2c_df = pd.read_csv(c2c_file)

    ibm_prof = profile_dataframe(ibm_df, DATASET_IBM)
    c2c_prof = profile_dataframe(c2c_df, DATASET_CELL2CELL)

    profiles = {
        DATASET_IBM: ibm_prof,
        DATASET_CELL2CELL: c2c_prof,
    }
    write_json(METRICS_DIR / "dataset_profiles.json", profiles)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "data_dictionary.md").write_text(
        _build_data_dictionary_md(ibm_prof, c2c_prof),
        encoding="utf-8",
    )
    return profiles


if __name__ == "__main__":
    summary = run_profiling()
    for name, p in summary.items():
        print(f"{name}: {p['rows']} rows x {p['columns']} cols")
