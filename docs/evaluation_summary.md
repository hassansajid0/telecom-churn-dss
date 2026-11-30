# End-to-End Evaluation Summary (Measured Outputs)

- **Pipeline Execution Time:** 1211.61s
- **Fixed Split Seed:** `random_state=42` (stratified 80/20 held-out test partitions)
- **Data Validation Passed:** `True`

## 1. Split & Empirical Retention Audit (Component 1)
- **IBM Telco:** 5,634 train (26.54% churn) / 1,409 test (26.54% churn)
- **Cell2Cell:** 40,837 train (28.82% churn) / 10,210 test (28.81% churn)
- **Cell2Cell Empirical Retention Response:** 1,745 customers had retention calls; 50.49% accepted at least one retention offer (motivating conservative 30% assumption).

## 2. Within-Dataset Results — IBM Telco Customer Churn
- **Selected Downstream Classifier:** `xgboost` (Imbalance: `none`, Calibration: `none`)

| Stage | Model | Imbalance | Calibration | CV PR-AUC | Test PR-AUC | Test Brier | Test ROC-AUC | Test F1 | Accuracy (Sec.) | Selected |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline_reference | `logistic_regression` | `none` | `none` | 0.6608 | 0.6371 | 0.1375 | 0.8423 | 0.5782 | 0.7991 |  |
| baseline_reference | `decision_tree` | `none` | `none` | 0.6297 | 0.6298 | 0.1385 | 0.8360 | 0.5434 | 0.7949 |  |
| portfolio_best_per_family | `logistic_regression` | `none` | `none` | 0.6611 | 0.6352 | 0.1378 | 0.8419 | 0.5786 | 0.7984 |  |
| portfolio_best_per_family | `random_forest` | `none` | `none` | 0.6619 | 0.6521 | 0.1362 | 0.8424 | 0.5749 | 0.7984 |  |
| portfolio_best_per_family | `xgboost` | `none` | `none` | 0.6668 | 0.6622 | 0.1353 | 0.8460 | 0.5937 | 0.8077 | YES |
| portfolio_best_per_family | `lightgbm` | `class_weight` | `platt` | 0.6478 | 0.6546 | 0.1366 | 0.8423 | 0.5719 | 0.7991 |  |

### Survival Analysis (Component 2)
- **Duration Column:** `tenure` (tenure-derived features excluded from covariates)
- **Cox PH Concordance Index:** Train = 0.8607, Held-Out Test = 0.8475
- **Proportional Hazards Check:** 21/29 covariates satisfy PH (p >= 0.05); 8 show time-dependent departure (penalizer=0.08 applied).

### Plain-Language Explanations (Component 3)
- **Held-Out Records Explained (SHAP):** 1,409
- **LIME Cross-Check Sample Size:** 100
- **Mean Top-3 Feature & Direction Agreement (SHAP vs. LIME):** 60.0% (1.8/3 matched)
- **Sign Faithfulness Rate:** 100.0%
- **Flesch Reading Ease:** Mean = 82.66 (Min = 64.42, 100.0% > 60)

### Cost-Aware Recommendations vs. Naive Baseline (Component 4)
- **Cost-Aware Targeted Contacts:** 1,130 / 1,409 (80.2%)
- **Cost-Aware Projected Net Saving (£5 contact / £15 offer / 30% success):** £215,346.02
- **Naive `p >= 0.5` Contacts:** 293 (20.79%)
- **Naive `p >= 0.5` Projected Net Saving:** £124,092.15
- **Incremental Gain Over Naive Baseline:** +£91,253.87
- **Offer Tier Distribution:** {'Light Offer': 847, 'Premium Offer': 283, 'No Contact': 279}
- **Urgency Distribution:** {'Standard Urgency': 1087, 'Not Targeted': 279, 'Medium Urgency': 28, 'High Urgency': 15}

## 2. Within-Dataset Results — Cell2Cell Telecom Churn
- **Selected Downstream Classifier:** `xgboost` (Imbalance: `none`, Calibration: `none`)

| Stage | Model | Imbalance | Calibration | CV PR-AUC | Test PR-AUC | Test Brier | Test ROC-AUC | Test F1 | Accuracy (Sec.) | Selected |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline_reference | `logistic_regression` | `none` | `none` | 0.3828 | 0.3804 | 0.1986 | 0.6150 | 0.0679 | 0.7120 |  |
| baseline_reference | `decision_tree` | `none` | `none` | 0.4003 | 0.3898 | 0.1963 | 0.6276 | 0.1545 | 0.7160 |  |
| portfolio_best_per_family | `logistic_regression` | `none` | `isotonic` | 0.3783 | 0.3748 | 0.1983 | 0.6152 | 0.0094 | 0.7122 |  |
| portfolio_best_per_family | `random_forest` | `none` | `platt` | 0.4442 | 0.4348 | 0.1912 | 0.6617 | 0.1478 | 0.7188 |  |
| portfolio_best_per_family | `xgboost` | `none` | `none` | 0.4609 | 0.4553 | 0.1884 | 0.6764 | 0.2048 | 0.7224 | YES |
| portfolio_best_per_family | `lightgbm` | `none` | `none` | 0.4575 | 0.4545 | 0.1887 | 0.6730 | 0.2039 | 0.7224 |  |

### Survival Analysis (Component 2)
- **Duration Column:** `MonthsInService` (tenure-derived features excluded from covariates)
- **Cox PH Concordance Index:** Train = 0.7931, Held-Out Test = 0.7927
- **Proportional Hazards Check:** 51/66 covariates satisfy PH (p >= 0.05); 15 show time-dependent departure (penalizer=0.08 applied).

### Plain-Language Explanations (Component 3)
- **Held-Out Records Explained (SHAP):** 10,210
- **LIME Cross-Check Sample Size:** 100
- **Mean Top-3 Feature & Direction Agreement (SHAP vs. LIME):** 20.0% (0.6/3 matched)
- **Sign Faithfulness Rate:** 100.0%
- **Flesch Reading Ease:** Mean = 88.62 (Min = 66.74, 100.0% > 60)

### Cost-Aware Recommendations vs. Naive Baseline (Component 4)
- **Cost-Aware Targeted Contacts:** 10,138 / 10,210 (99.29%)
- **Cost-Aware Projected Net Saving (£5 contact / £15 offer / 30% success):** £605,408.84
- **Naive `p >= 0.5` Contacts:** 622 (6.09%)
- **Naive `p >= 0.5` Projected Net Saving:** £66,462.22
- **Incremental Gain Over Naive Baseline:** +£538,946.62
- **Offer Tier Distribution:** {'Light Offer': 7603, 'Premium Offer': 2535, 'No Contact': 72}
- **Urgency Distribution:** {'Standard Urgency': 10059, 'Medium Urgency': 75, 'Not Targeted': 72, 'High Urgency': 4}

## 3. Cross-Dataset Transfer Results (6 Shared Features Only)

| Direction | Selected Model | In-Domain Shared PR-AUC | Cross-Dataset PR-AUC | Cross-Dataset Brier | Cross-Dataset ROC-AUC | Mean Cross Flesch |
|---|---|---:|---:|---:|---:|---:|
| `ibm_to_cell2cell` | `xgboost` (none, none) | 0.6368 | 0.2776 | 0.2391 | 0.4819 | 85.17 |
| `cell2cell_to_ibm` | `xgboost` (none, none) | 0.3788 | 0.2018 | 0.2125 | 0.3593 | 81.39 |