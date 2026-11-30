# Model Card — xgboost (IBM Telco Customer Churn)

## 1. Model Overview
- **Track:** Within-Dataset Native Features
- **Selected Architecture:** `xgboost`
- **Imbalance Handling (CV Training Folds Only):** `none`
- **Post-Hoc Calibration:** `none`
- **Feature Count (Preprocessed):** 52
- **Training / Held-Out Split:** 5,634 train / 1,409 held-out (stratified 80/20, `random_state=42`)

## 2. Performance Metrics

| Metric | 5-Fold CV (Train Partition) | Held-Out Test Partition (20%) |
|---|---:|---:|
| **PR-AUC (Churn Class — Primary)** | 0.6668 | 0.6622 |
| **Brier Score (Calibration — Primary)** | 0.1339 | 0.1353 |
| ROC-AUC | - | 0.846 |
| F1 (Churn Class) | - | 0.5937 |
| Precision (Churn Class) | - | 0.6758 |
| Recall (Churn Class) | - | 0.5294 |
| Accuracy (Secondary Only) | - | 0.8077 |

## 3. Companion Survival Model (Cox Proportional Hazards + Kaplan–Meier)
- **Duration Variable:** `tenure`
- **Cox Concordance Index (Train):** 0.8607
- **Cox Concordance Index (Held-Out Test):** 0.8475
- **Covariates Used (Tenure Bins Excluded):** 29
- **Proportional Hazards Check:** 21/29 covariates satisfy PH (p >= 0.05); 8 show time-dependent departure (penalizer=0.08 applied).

## 4. Intended Use & Limitations
- Intended strictly as decision support alongside plain-language explanations and cost-aware offer rankings.
- Trained on a single-snapshot public benchmark dataset; does not reflect longitudinal covariate shifts.
- Predicted churn probabilities represent statistical associations rather than causal intervention outcomes.
- Cross-dataset generalisation is bounded by narrow feature overlap between IBM Telco and Cell2Cell.