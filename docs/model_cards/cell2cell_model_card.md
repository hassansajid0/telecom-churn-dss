# Model Card — xgboost (Cell2Cell Telecom Churn)

## 1. Model Overview
- **Track:** Within-Dataset Native Features
- **Selected Architecture:** `xgboost`
- **Imbalance Handling (CV Training Folds Only):** `none`
- **Post-Hoc Calibration:** `none`
- **Feature Count (Preprocessed):** 105
- **Training / Held-Out Split:** 40,837 train / 10,210 held-out (stratified 80/20, `random_state=42`)

## 2. Performance Metrics

| Metric | 5-Fold CV (Train Partition) | Held-Out Test Partition (20%) |
|---|---:|---:|
| **PR-AUC (Churn Class — Primary)** | 0.4609 | 0.4553 |
| **Brier Score (Calibration — Primary)** | 0.1876 | 0.1884 |
| ROC-AUC | - | 0.6764 |
| F1 (Churn Class) | - | 0.2048 |
| Precision (Churn Class) | - | 0.5868 |
| Recall (Churn Class) | - | 0.1241 |
| Accuracy (Secondary Only) | - | 0.7224 |

## 3. Companion Survival Model (Cox Proportional Hazards + Kaplan–Meier)
- **Duration Variable:** `MonthsInService`
- **Cox Concordance Index (Train):** 0.7931
- **Cox Concordance Index (Held-Out Test):** 0.7927
- **Covariates Used (Tenure Bins Excluded):** 66
- **Proportional Hazards Check:** 51/66 covariates satisfy PH (p >= 0.05); 15 show time-dependent departure (penalizer=0.08 applied).

## 4. Intended Use & Limitations
- Intended strictly as decision support alongside plain-language explanations and cost-aware offer rankings.
- Trained on a single-snapshot public benchmark dataset; does not reflect longitudinal covariate shifts.
- Predicted churn probabilities represent statistical associations rather than causal intervention outcomes.
- Cross-dataset generalisation is bounded by narrow feature overlap between IBM Telco and Cell2Cell.