from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score,
)

from src.common.config import MODEL_CARDS_DIR


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_arr >= threshold).astype(int)

    prob_true, prob_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=10, strategy="uniform")

    return {
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "f1_churn": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "precision_churn": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall_churn": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "accuracy_secondary": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "calibration_bins": {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true],
        },
    }


def write_model_card(
    filename: str,
    model_name: str,
    dataset_label: str,
    track_description: str,
    imbalance_strategy: str,
    calibration_method: str,
    feature_count: int,
    train_size: int,
    test_size: int,
    cv_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    survival_summary: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> Path:
    MODEL_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    card_path = MODEL_CARDS_DIR / filename

    lim_items = limitations or [
        "Trained on a single-snapshot public benchmark dataset; does not reflect longitudinal covariate shifts.",
        "Predicted churn probabilities represent statistical associations rather than causal intervention outcomes.",
        "Cross-dataset generalisation is bounded by narrow feature overlap between IBM Telco and Cell2Cell.",
    ]

    lines = [
        f"# Model Card — {model_name} ({dataset_label})",
        "",
        "## 1. Model Overview",
        f"- **Track:** {track_description}",
        f"- **Selected Architecture:** `{model_name}`",
        f"- **Imbalance Handling (CV Training Folds Only):** `{imbalance_strategy}`",
        f"- **Post-Hoc Calibration:** `{calibration_method}`",
        f"- **Feature Count (Preprocessed):** {feature_count}",
        f"- **Training / Held-Out Split:** {train_size:,} train / {test_size:,} held-out (stratified 80/20, `random_state=42`)",
        "",
        "## 2. Performance Metrics",
        "",
        "| Metric | 5-Fold CV (Train Partition) | Held-Out Test Partition (20%) |",
        "|---|---:|---:|",
        f"| **PR-AUC (Churn Class — Primary)** | {cv_metrics.get('pr_auc', '-')} | {test_metrics.get('pr_auc', '-')} |",
        f"| **Brier Score (Calibration — Primary)** | {cv_metrics.get('brier_score', '-')} | {test_metrics.get('brier_score', '-')} |",
        f"| ROC-AUC | {cv_metrics.get('roc_auc', '-')} | {test_metrics.get('roc_auc', '-')} |",
        f"| F1 (Churn Class) | {cv_metrics.get('f1_churn', '-')} | {test_metrics.get('f1_churn', '-')} |",
        f"| Precision (Churn Class) | {cv_metrics.get('precision_churn', '-')} | {test_metrics.get('precision_churn', '-')} |",
        f"| Recall (Churn Class) | {cv_metrics.get('recall_churn', '-')} | {test_metrics.get('recall_churn', '-')} |",
        f"| Accuracy (Secondary Only) | {cv_metrics.get('accuracy_secondary', '-')} | {test_metrics.get('accuracy_secondary', '-')} |",
        "",
    ]

    if survival_summary:
        lines.extend([
            "## 3. Companion Survival Model (Cox Proportional Hazards + Kaplan–Meier)",
            f"- **Duration Variable:** `{survival_summary.get('duration_col')}`",
            f"- **Cox Concordance Index (Train):** {survival_summary.get('train_c_index')}",
            f"- **Cox Concordance Index (Held-Out Test):** {survival_summary.get('test_c_index')}",
            f"- **Covariates Used (Tenure Bins Excluded):** {survival_summary.get('covariates_count')}",
            f"- **Proportional Hazards Check:** {survival_summary.get('ph_check_summary')}",
            "",
        ])

    lines.extend([
        "## 4. Intended Use & Limitations",
        "- Intended strictly as decision support alongside plain-language explanations and cost-aware offer rankings.",
    ])
    for item in lim_items:
        lines.append(f"- {item}")

    card_path.write_text("\n".join(lines), encoding="utf-8")
    return card_path
