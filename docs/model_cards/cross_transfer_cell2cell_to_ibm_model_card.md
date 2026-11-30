# Model Card — xgboost (Cell2Cell Telecom Churn -> IBM Telco Customer Churn)

## 1. Model Overview
- **Track:** Cross-Dataset Transfer (6 Shared Features Only)
- **Selected Architecture:** `xgboost`
- **Imbalance Handling (CV Training Folds Only):** `none`
- **Post-Hoc Calibration:** `none`
- **Feature Count (Preprocessed):** 11
- **Training / Held-Out Split:** 40,837 train / 1,409 held-out (stratified 80/20, `random_state=42`)

## 2. Performance Metrics

| Metric | 5-Fold CV (Train Partition) | Held-Out Test Partition (20%) |
|---|---:|---:|
| **PR-AUC (Churn Class — Primary)** | 0.3788 | 0.2018 |
| **Brier Score (Calibration — Primary)** | 0.1985 | 0.2125 |
| ROC-AUC | 0.6135 | 0.3593 |
| F1 (Churn Class) | 0.0181 | 0.0 |
| Precision (Churn Class) | 0.5745 | 0.0 |
| Recall (Churn Class) | 0.0092 | 0.0 |
| Accuracy (Secondary Only) | 0.7125 | 0.7303 |

## 4. Intended Use & Limitations
- Intended strictly as decision support alongside plain-language explanations and cost-aware offer rankings.
- Trained strictly on the 6 aligned shared features due to structural schema mismatch between IBM Telco and Cell2Cell.
- Demonstrates empirical domain-shift drop relative to within-dataset native models (Spec 1 & Spec 2).