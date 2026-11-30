from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import (
    CELL2CELL_RAW_FILENAME,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATASET_CELL2CELL,
    DATASET_IBM,
    DOCS_DIR,
    IBM_RAW_FILENAME,
    METRICS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
)
from src.common.io_utils import write_json

IBM_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

IBM_TENURE_DERIVED_COLS = ["tenure_band", "charge_per_tenure_month", "TotalCharges"]
C2C_LEAKAGE_PROXY_COLS = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]
C2C_TENURE_DERIVED_COLS = ["tenure_band"]

SHARED_FEATURE_COLS = [
    "tenure_months",
    "monthly_bill",
    "estimated_total_spend",
    "has_partner_mapped",
    "has_dependents_mapped",
    "senior_adult_mapped",
]
SHARED_NUMERIC_COLS = ["tenure_months", "monthly_bill", "estimated_total_spend"]
SHARED_CAT_COLS = ["has_partner_mapped", "has_dependents_mapped", "senior_adult_mapped"]


def _bin_tenure(series: pd.Series) -> pd.Series:
    return pd.cut(
        series.astype(float),
        bins=[-1, 12, 24, 48, 1000],
        labels=["0-12m", "13-24m", "25-48m", "49+m"],
    ).astype(str)


def clean_ibm_telco(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = raw_df.copy()
    df["customer_id"] = df["customerID"].astype(str)
    df["actual_churn"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)

    tc = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    new_cust_mask = (df["tenure"] == 0) & tc.isna()
    tc = tc.where(~new_cust_mask, 0.0)
    df["TotalCharges"] = tc

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna("Missing")
    df["add_on_count"] = sum((df[c].astype(str) == "Yes").astype(int) for c in IBM_ADDON_COLS)
    df["charge_per_tenure_month"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / np.maximum(df["tenure"], 1),
        df["MonthlyCharges"],
    )
    df["tenure_band"] = _bin_tenure(df["tenure"])
    df["monthly_billing"] = df["MonthlyCharges"].astype(float)

    drop_cols = ["customerID", "Churn", "customer_id", "actual_churn", "monthly_billing"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    cat_cols = df[feature_cols].select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat_cols:
        df[c] = df[c].fillna("Missing").astype(str)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    return df, num_cols, cat_cols


def clean_cell2cell(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], dict[str, Any]]:
    df = raw_df.copy()
    df["customer_id"] = df["CustomerID"].astype(str)
    df["actual_churn"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)

    called_mask = df["RetentionCalls"] > 0
    total_calls = int(df["RetentionCalls"].sum())
    total_accepted = int(df["RetentionOffersAccepted"].sum())
    retention_stats = {
        "customers_with_retention_calls": int(called_mask.sum()),
        "pct_customers_called_retention": round(100.0 * float(called_mask.mean()), 2),
        "offer_acceptance_rate_per_called_customer_pct": round(
            100.0 * float((df.loc[called_mask, "RetentionOffersAccepted"] > 0).mean()), 2
        ),
        "total_offers_accepted_over_total_calls_pct": round(
            100.0 * total_accepted / max(total_calls, 1), 2
        ),
    }

    df = df.drop(columns=C2C_LEAKAGE_PROXY_COLS)

    df["drop_block_rate"] = (
        (df["DroppedCalls"].fillna(0) + df["BlockedCalls"].fillna(0))
        / np.maximum(df["OutboundCalls"].fillna(0) + df["InboundCalls"].fillna(0), 1.0)
    )
    df["revenue_per_minute"] = (
        np.maximum(df["MonthlyRevenue"].fillna(0.0), 0.0)
        / np.maximum(df["MonthlyMinutes"].fillna(0.0), 1.0)
    )
    df["tenure_band"] = _bin_tenure(df["MonthsInService"])
    df["monthly_billing"] = np.maximum(df["MonthlyRevenue"].fillna(df["MonthlyRevenue"].median()), 0.0)

    drop_cols = ["CustomerID", "Churn", "customer_id", "actual_churn", "monthly_billing"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    cat_cols = df[feature_cols].select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat_cols:
        df[c] = df[c].fillna("Missing").astype(str)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    return df, num_cols, cat_cols, retention_stats


def build_shared_feature_table(df_clean: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df_clean.index)
    out["customer_id"] = df_clean["customer_id"].astype(str)
    out["actual_churn"] = df_clean["actual_churn"].astype(int)

    if dataset_name == DATASET_IBM:
        out["tenure_months"] = df_clean["tenure"].astype(float)
        out["monthly_bill"] = df_clean["MonthlyCharges"].astype(float)
        out["estimated_total_spend"] = df_clean["TotalCharges"].astype(float)
        out["has_partner_mapped"] = df_clean["Partner"].astype(str)
        out["has_dependents_mapped"] = df_clean["Dependents"].astype(str)
        out["senior_adult_mapped"] = df_clean["SeniorCitizen"].astype(str)
        out["monthly_billing"] = df_clean["MonthlyCharges"].astype(float)
    elif dataset_name == DATASET_CELL2CELL:
        out["tenure_months"] = df_clean["MonthsInService"].astype(float)
        out["monthly_bill"] = df_clean["MonthlyRevenue"].astype(float)
        out["estimated_total_spend"] = (
            np.maximum(df_clean["MonthlyRevenue"], 0.0) * df_clean["MonthsInService"].astype(float)
        )
        out["has_partner_mapped"] = df_clean["MaritalStatus"].replace({"Unknown": "Missing"}).astype(str)
        out["has_dependents_mapped"] = df_clean["ChildrenInHH"].astype(str)
        age = pd.to_numeric(df_clean["AgeHH1"], errors="coerce")
        out["senior_adult_mapped"] = np.where(
            age.isna() | (age <= 0),
            "Missing",
            np.where(age >= 60, "Yes", "No"),
        )
        out["monthly_billing"] = df_clean["monthly_billing"].astype(float)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return out


def make_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    rare_min_freq: float | None = 0.01,
) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        (
            "ohe",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist" if rare_min_freq else "ignore",
                min_frequency=rare_min_freq,
                sparse_output=False,
            ),
        ),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_encoded_to_parent_map(preprocessor: ColumnTransformer) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for trans_name, trans_pipe, cols in preprocessor.transformers_:
        if trans_name == "remainder":
            continue
        if trans_name == "num":
            for c in cols:
                mapping[f"num__{c}"] = c
        elif trans_name == "cat":
            ohe = trans_pipe.named_steps["ohe"]
            out_names = ohe.get_feature_names_out(cols)
            sorted_cols = sorted(cols, key=len, reverse=True)
            for out_name in out_names:
                parent = out_name
                for c in sorted_cols:
                    if out_name == c or out_name.startswith(f"{c}_"):
                        parent = c
                        break
                mapping[f"cat__{out_name}"] = parent
    return mapping


def _stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        stratify=df["actual_churn"],
        random_state=RANDOM_SEED,
    )
    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)


def _write_alignment_docs(
    ibm_num: list[str],
    ibm_cat: list[str],
    c2c_num: list[str],
    c2c_cat: list[str],
    retention_stats: dict[str, Any],
) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Cross-Dataset Alignment & Category Mapping Report (Component 1)",
        "",
        "## 1. Empirical Overlap Audit",
        "- **IBM Telco Customer Churn**: 21 raw columns focused on demographic flags, contract type, payment method, internet/streaming/security add-ons, and billing.",
        "- **Cell2Cell Telecom Churn**: 58 raw columns focused on call volume, overage/roaming minutes, dropped/blocked calls, handset age/price, credit tier, and household metrics.",
        "- **Critical Structural Finding**: Cell2Cell contains **no contract type, payment method, internet service, or add-on service indicators**. Genuine direct overlap is restricted to core tenure and monthly billing fields plus narrow demographic proxies.",
        "",
        "## 2. Category & Feature Mapping Table (Shared Transfer Protocol)",
        "",
        "| Shared Feature | IBM Telco Source | Cell2Cell Source | Mapping / Alignment Rule |",
        "|---|---|---|---|",
        "| `tenure_months` | `tenure` (months, 0–72) | `MonthsInService` (months, 6–61) | Direct numeric alignment (months) |",
        "| `monthly_bill` | `MonthlyCharges` | `MonthlyRevenue` | Direct numeric alignment; training-fold median imputation for Cell2Cell nulls |",
        "| `estimated_total_spend` | `TotalCharges` (`0` when `tenure==0`) | `max(MonthlyRevenue, 0) × MonthsInService` | Derived cumulative spend alignment |",
        "| `has_partner_mapped` | `Partner` (`Yes`/`No`) | `MaritalStatus` (`Yes`/`No`/`Unknown`) | `Unknown` mapped to explicit `Missing` category |",
        "| `has_dependents_mapped` | `Dependents` (`Yes`/`No`) | `ChildrenInHH` (`Yes`/`No`) | Direct binary household indicator mapping |",
        "| `senior_adult_mapped` | `SeniorCitizen` (`0`→`No`, `1`→`Yes`) | `AgeHH1 >= 60` (`<=0` or null→`Missing`) | Age threshold indicator alignment |",
        "",
        "## 3. Leakage Removal & Survival Collinearity Guards",
        "- **Removed identifiers**: `customerID` (IBM) and `CustomerID` (Cell2Cell) excluded from all feature matrices.",
        f"- **Removed direct retention-action proxies (Cell2Cell)**: `{', '.join(C2C_LEAKAGE_PROXY_COLS)}` excluded from modelling (retained strictly in audit summary to motivate Component 4's offer response rate: "
        f"{retention_stats['offer_acceptance_rate_per_called_customer_pct']}% customer-level acceptance among retention calls).",
        f"- **Survival Covariate Exclusion (Spec 2)**: `{', '.join(IBM_TENURE_DERIVED_COLS)}` (IBM) and `{', '.join(C2C_TENURE_DERIVED_COLS)}` (Cell2Cell) are excluded from Cox PH covariates because `tenure` / `MonthsInService` is the survival duration variable.",
        "",
        "## 4. Three-Step Modelling Alignment Protocol",
        "1. Profile full overlap early (documented above).",
        f"2. Train and evaluate primary operational models within each dataset using full native features (IBM: {len(ibm_num)+len(ibm_cat)} features; Cell2Cell: {len(c2c_num)+len(c2c_cat)} features).",
        f"3. Evaluate bidirectional cross-dataset transfer (`IBM → Cell2Cell` and `Cell2Cell → IBM`) strictly on the {len(SHARED_FEATURE_COLS)} aligned shared features.",
    ]
    (DOCS_DIR / "alignment_issues.md").write_text("\n".join(lines), encoding="utf-8")


def validate_prepared_splits(
    raw_ibm: pd.DataFrame,
    raw_c2c: pd.DataFrame,
    ibm_tr: pd.DataFrame,
    ibm_te: pd.DataFrame,
    c2c_tr: pd.DataFrame,
    c2c_te: pd.DataFrame,
    ibm_features: list[str],
    c2c_features: list[str],
) -> dict[str, Any]:
    assert len(ibm_tr) + len(ibm_te) == len(raw_ibm), "IBM row count mismatch!"
    assert len(c2c_tr) + len(c2c_te) == len(raw_c2c), "Cell2Cell row count mismatch!"
    assert set(ibm_tr["customer_id"]).isdisjoint(set(ibm_te["customer_id"])), "IBM train/test ID leak!"
    assert set(c2c_tr["customer_id"]).isdisjoint(set(c2c_te["customer_id"])), "C2C train/test ID leak!"

    ibm_diff = abs(ibm_tr["actual_churn"].mean() - ibm_te["actual_churn"].mean())
    c2c_diff = abs(c2c_tr["actual_churn"].mean() - c2c_te["actual_churn"].mean())
    assert ibm_diff < 0.002, f"IBM stratification mismatch: {ibm_diff}"
    assert c2c_diff < 0.002, f"C2C stratification mismatch: {c2c_diff}"

    forbidden = {"customerID", "CustomerID", "customer_id", "Churn", "actual_churn"} | set(C2C_LEAKAGE_PROXY_COLS)
    assert forbidden.isdisjoint(set(ibm_features)), f"Forbidden cols in IBM features: {forbidden & set(ibm_features)}"
    assert forbidden.isdisjoint(set(c2c_features)), f"Forbidden cols in C2C features: {forbidden & set(c2c_features)}"

    assert not ibm_tr[ibm_features].isna().any().any(), "Unexpected nulls in IBM train features!"
    assert not ibm_te[ibm_features].isna().any().any(), "Unexpected nulls in IBM test features!"

    return {
        "ibm_train_rows": int(len(ibm_tr)),
        "ibm_test_rows": int(len(ibm_te)),
        "ibm_train_churn_rate": round(float(ibm_tr["actual_churn"].mean()), 4),
        "ibm_test_churn_rate": round(float(ibm_te["actual_churn"].mean()), 4),
        "c2c_train_rows": int(len(c2c_tr)),
        "c2c_test_rows": int(len(c2c_te)),
        "c2c_train_churn_rate": round(float(c2c_tr["actual_churn"].mean()), 4),
        "c2c_test_churn_rate": round(float(c2c_te["actual_churn"].mean()), 4),
        "validation_passed": True,
    }


def run_data_pipeline() -> dict[str, Any]:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_ibm = pd.read_csv(DATA_RAW_DIR / IBM_RAW_FILENAME)
    raw_c2c = pd.read_csv(DATA_RAW_DIR / CELL2CELL_RAW_FILENAME)

    ibm_clean, ibm_num, ibm_cat = clean_ibm_telco(raw_ibm)
    c2c_clean, c2c_num, c2c_cat, retention_stats = clean_cell2cell(raw_c2c)

    ibm_tr, ibm_te = _stratified_split(ibm_clean)
    c2c_tr, c2c_te = _stratified_split(c2c_clean)

    c2c_rev_med = float(c2c_tr["MonthlyRevenue"].median())
    c2c_tr["monthly_billing"] = np.maximum(c2c_tr["MonthlyRevenue"].fillna(c2c_rev_med), 0.0)
    c2c_te["monthly_billing"] = np.maximum(c2c_te["MonthlyRevenue"].fillna(c2c_rev_med), 0.0)

    ibm_shared_tr = build_shared_feature_table(ibm_tr, DATASET_IBM)
    ibm_shared_te = build_shared_feature_table(ibm_te, DATASET_IBM)
    c2c_shared_tr = build_shared_feature_table(c2c_tr, DATASET_CELL2CELL)
    c2c_shared_te = build_shared_feature_table(c2c_te, DATASET_CELL2CELL)

    ibm_tr.to_parquet(DATA_PROCESSED_DIR / "ibm_train_native.parquet", index=False)
    ibm_te.to_parquet(DATA_PROCESSED_DIR / "ibm_test_native.parquet", index=False)
    c2c_tr.to_parquet(DATA_PROCESSED_DIR / "c2c_train_native.parquet", index=False)
    c2c_te.to_parquet(DATA_PROCESSED_DIR / "c2c_test_native.parquet", index=False)

    ibm_shared_tr.to_parquet(DATA_PROCESSED_DIR / "ibm_train_shared.parquet", index=False)
    ibm_shared_te.to_parquet(DATA_PROCESSED_DIR / "ibm_test_shared.parquet", index=False)
    c2c_shared_tr.to_parquet(DATA_PROCESSED_DIR / "c2c_train_shared.parquet", index=False)
    c2c_shared_te.to_parquet(DATA_PROCESSED_DIR / "c2c_test_shared.parquet", index=False)

    ibm_features = ibm_num + ibm_cat
    c2c_features = c2c_num + c2c_cat

    validation_stats = validate_prepared_splits(
        raw_ibm, raw_c2c, ibm_tr, ibm_te, c2c_tr, c2c_te, ibm_features, c2c_features
    )
    _write_alignment_docs(ibm_num, ibm_cat, c2c_num, c2c_cat, retention_stats)

    manifest = {
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "validation": validation_stats,
        "ibm_telco": {
            "numeric_cols": ibm_num,
            "categorical_cols": ibm_cat,
            "feature_cols": ibm_features,
            "duration_col": "tenure",
            "cox_excluded_cols": ["tenure"] + IBM_TENURE_DERIVED_COLS,
        },
        "cell2cell": {
            "numeric_cols": c2c_num,
            "categorical_cols": c2c_cat,
            "feature_cols": c2c_features,
            "duration_col": "MonthsInService",
            "cox_excluded_cols": ["MonthsInService"] + C2C_TENURE_DERIVED_COLS,
            "retention_empirical_stats": retention_stats,
            "train_median_monthly_revenue": c2c_rev_med,
        },
        "shared": {
            "numeric_cols": SHARED_NUMERIC_COLS,
            "categorical_cols": SHARED_CAT_COLS,
            "feature_cols": SHARED_FEATURE_COLS,
        },
    }
    write_json(DATA_PROCESSED_DIR / "split_manifest.json", manifest)
    write_json(METRICS_DIR / "pipeline_validation.json", manifest)
    return manifest


if __name__ == "__main__":
    res = run_data_pipeline()
    print("Data pipeline validation:", res["validation"])
