from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import (
    DATASET_CELL2CELL,
    DATASET_IBM,
    DATASET_LABELS,
    DOCS_DIR,
    METRICS_DIR,
    OUTPUTS_DIR,
)
from src.common.io_utils import read_json


def generate_evaluation_summary_md() -> Path:
    summary = read_json(OUTPUTS_DIR / "summary_metrics.json")
    cross_df = pd.read_csv(METRICS_DIR / "cross_dataset_transfer.csv")

    lines = [
        "# End-to-End Evaluation Summary (Measured Outputs)",
        "",
        f"- **Pipeline Execution Time:** {summary['pipeline_runtime_seconds']}s",
        f"- **Fixed Split Seed:** `random_state={summary['random_seed']}` (stratified 80/20 held-out test partitions)",
        f"- **Data Validation Passed:** `{summary['data_validation']['validation_passed']}`",
        "",
        "## 1. Split & Empirical Retention Audit (Component 1)",
        f"- **IBM Telco:** {summary['data_validation']['ibm_train_rows']:,} train ({summary['data_validation']['ibm_train_churn_rate']*100:.2f}% churn) / "
        f"{summary['data_validation']['ibm_test_rows']:,} test ({summary['data_validation']['ibm_test_churn_rate']*100:.2f}% churn)",
        f"- **Cell2Cell:** {summary['data_validation']['c2c_train_rows']:,} train ({summary['data_validation']['c2c_train_churn_rate']*100:.2f}% churn) / "
        f"{summary['data_validation']['c2c_test_rows']:,} test ({summary['data_validation']['c2c_test_churn_rate']*100:.2f}% churn)",
        f"- **Cell2Cell Empirical Retention Response:** {summary['cell2cell_empirical_retention']['customers_with_retention_calls']:,} customers had retention calls; "
        f"{summary['cell2cell_empirical_retention']['offer_acceptance_rate_per_called_customer_pct']:.2f}% accepted at least one retention offer (motivating conservative 30% assumption).",
        "",
    ]

    for ds in (DATASET_IBM, DATASET_CELL2CELL):
        ds_info = summary["within_dataset"][ds]
        bench = pd.DataFrame(ds_info["benchmark_table"])
        cox = ds_info["cox_diagnostics"]
        xai = ds_info["xai_summary"]
        rec = ds_info["recommendation_baseline_comparison"]

        lines.extend([
            f"## 2. Within-Dataset Results — {DATASET_LABELS[ds]}",
            f"- **Selected Downstream Classifier:** `{ds_info['selected_model']}` (Imbalance: `{ds_info['imbalance_strategy']}`, Calibration: `{ds_info['calibration_method']}`)",
            "",
            "| Stage | Model | Imbalance | Calibration | CV PR-AUC | Test PR-AUC | Test Brier | Test ROC-AUC | Test F1 | Accuracy (Sec.) | Selected |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for _, r in bench.iterrows():
            lines.append(
                f"| {r['stage']} | `{r['model']}` | `{r['imbalance']}` | `{r['calibration']}` | "
                f"{r['cv_pr_auc']:.4f} | {r['test_pr_auc']:.4f} | {r['test_brier']:.4f} | "
                f"{r['test_roc_auc']:.4f} | {r['test_f1_churn']:.4f} | {r['test_accuracy_secondary']:.4f} | "
                f"{'YES' if r.get('is_selected_downstream') == True else ''} |"
            )

        lines.extend([
            "",
            "### Survival Analysis (Component 2)",
            f"- **Duration Column:** `{cox['duration_col']}` (tenure-derived features excluded from covariates)",
            f"- **Cox PH Concordance Index:** Train = {cox['train_c_index']}, Held-Out Test = {cox['test_c_index']}",
            f"- **Proportional Hazards Check:** {cox['ph_check_summary']}",
            "",
            "### Plain-Language Explanations (Component 3)",
            f"- **Held-Out Records Explained (SHAP):** {xai['n_explained']:,}",
            f"- **LIME Cross-Check Sample Size:** {xai['n_lime_compared']}",
            f"- **Mean Top-3 Feature & Direction Agreement (SHAP vs. LIME):** {xai['mean_top3_direction_agreement_pct']}% ({xai['mean_matched_features_out_of_3']}/3 matched)",
            f"- **Sign Faithfulness Rate:** {xai['sign_faithfulness_rate_pct']}%",
            f"- **Flesch Reading Ease:** Mean = {xai['mean_flesch_reading_ease']} (Min = {xai['min_flesch_reading_ease']}, {xai['pct_above_target_60']}% > 60)",
            "",
            "### Cost-Aware Recommendations vs. Naive Baseline (Component 4)",
            f"- **Cost-Aware Targeted Contacts:** {rec['cost_aware_contacts']:,} / {rec['n_customers']:,} ({rec['cost_aware_contact_rate_pct']}%)",
            f"- **Cost-Aware Projected Net Saving (£5 contact / £15 offer / 30% success):** £{rec['cost_aware_projected_saving']:,.2f}",
            f"- **Naive `p >= 0.5` Contacts:** {rec['naive_contacts']:,} ({rec['naive_contact_rate_pct']}%)",
            f"- **Naive `p >= 0.5` Projected Net Saving:** £{rec['naive_projected_saving']:,.2f}",
            f"- **Incremental Gain Over Naive Baseline:** +£{rec['incremental_saving_vs_naive']:,.2f}",
            f"- **Offer Tier Distribution:** {ds_info['offer_distribution']}",
            f"- **Urgency Distribution:** {ds_info['urgency_distribution']}",
            "",
        ])

    lines.extend([
        "## 3. Cross-Dataset Transfer Results (6 Shared Features Only)",
        "",
        "| Direction | Selected Model | In-Domain Shared PR-AUC | Cross-Dataset PR-AUC | Cross-Dataset Brier | Cross-Dataset ROC-AUC | Mean Cross Flesch |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in cross_df.iterrows():
        lines.append(
            f"| `{r['direction']}` | `{r['selected_model']}` ({r['imbalance_strategy']}, {r['calibration_method']}) | "
            f"{r['in_domain_shared_pr_auc']:.4f} | {r['cross_dataset_pr_auc']:.4f} | "
            f"{r['cross_dataset_brier']:.4f} | {r['cross_dataset_roc_auc']:.4f} | {r['cross_explanation_mean_flesch']:.2f} |"
        )

    out_path = DOCS_DIR / "evaluation_summary.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_evaluation_summary_md()
    print("Generated:", p)
