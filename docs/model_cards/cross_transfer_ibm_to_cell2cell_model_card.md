# Model Card — xgboost (IBM Telco Customer Churn -> Cell2Cell Telecom Churn)

## 1. Model Overview
- **Track:** Cross-Dataset Transfer (6 Shared Features Only)
- **Selected Architecture:** `xgboost`
- **Imbalance Handling (CV Training Folds Only):** `none`
- **Post-Hoc Calibration:** `none`
- **Feature Count (Preprocessed):** 9
- **Training / Held-Out Split:** 5,634 train / 10,210 held-out (stratified 80/20, `random_state=42`)

## 2. Performance Metrics

| Metric | 5-Fold CV (Train Partition) | Held-Out Test Partition (20%) |
|---|---:|---:|
| **PR-AUC (Churn Class — Primary)** | 0.6368 | 0.2776 |
| **Brier Score (Calibration — Primary)** | 0.1406 | 0.2391 |
| ROC-AUC | 0.8313 | 0.4819 |
| F1 (Churn Class) | 0.5631 | 0.1684 |
| Precision (Churn Class) | 0.663 | 0.2824 |
| Recall (Churn Class) | 0.4893 | 0.12 |
| Accuracy (Secondary Only) | 0.7984 | 0.6586 |

## 4. Intended Use & Limitations
- Intended strictly as decision support alongside plain-language explanations and cost-aware offer rankings.
- Trained strictly on the 6 aligned shared features due to structural schema mismatch between IBM Telco and Cell2Cell.
- Demonstrates empirical domain-shift drop relative to within-dataset native models (Spec 1 & Spec 2).