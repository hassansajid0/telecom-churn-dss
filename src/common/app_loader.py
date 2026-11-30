from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.common.config import (
    DATA_PROCESSED_DIR,
    DATASET_CELL2CELL,
    DATASET_IBM,
    DATASET_LABELS,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
)
from src.common.io_utils import read_json


def load_summary_metrics() -> dict[str, Any]:
    return read_json(OUTPUTS_DIR / "summary_metrics.json")


def load_unified_test_table(dataset_name: str) -> pd.DataFrame:
    return pd.read_parquet(OUTPUTS_DIR / f"{dataset_name}_unified_test.parquet")


def load_raw_test_features(dataset_name: str) -> pd.DataFrame:
    prefix = "ibm" if dataset_name == DATASET_IBM else "c2c"
    return pd.read_parquet(DATA_PROCESSED_DIR / f"{prefix}_test_native.parquet")


def load_benchmark_table(dataset_name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"{dataset_name}_model_benchmarks.csv")


def load_cross_dataset_table() -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / "cross_dataset_transfer.csv")


def load_sensitivity_table(dataset_name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"{dataset_name}_sensitivity.csv")


def load_serving_bundle(dataset_name: str) -> dict[str, Any]:
    return joblib.load(MODELS_DIR / f"{dataset_name}_serving.joblib")


def lookup_customer_record(
    unified_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    customer_id: str,
) -> tuple[dict[str, Any] | None, pd.DataFrame | None, str | None]:
    cid = str(customer_id).strip()
    if not cid:
        return None, None, "Please enter or select a customer identifier."

    match_uni = unified_df[unified_df["customer_id"].astype(str) == cid]
    match_raw = raw_test_df[raw_test_df["customer_id"].astype(str) == cid]
    if match_uni.empty or match_raw.empty:
        sample_ids = unified_df["customer_id"].astype(str).head(5).tolist()
        return (
            None,
            None,
            f"Customer ID '{cid}' was not found in this held-out cohort. Sample valid IDs: {', '.join(sample_ids)}.",
        )

    rec = match_uni.iloc[0].to_dict()
    rec["top_reasons"] = json.loads(rec["top_reasons_json"])
    return rec, match_raw.iloc[[0]].copy(), None


def figure_path(filename: str) -> Path | None:
    path = FIGURES_DIR / filename
    return path if path.exists() else None
