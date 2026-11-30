# Cross-Dataset Alignment & Category Mapping Report (Component 1)

## 1. Empirical Overlap Audit
- **IBM Telco Customer Churn**: 21 raw columns focused on demographic flags, contract type, payment method, internet/streaming/security add-ons, and billing.
- **Cell2Cell Telecom Churn**: 58 raw columns focused on call volume, overage/roaming minutes, dropped/blocked calls, handset age/price, credit tier, and household metrics.
- **Critical Structural Finding**: Cell2Cell contains **no contract type, payment method, internet service, or add-on service indicators**. Genuine direct overlap is restricted to core tenure and monthly billing fields plus narrow demographic proxies.

## 2. Category & Feature Mapping Table (Shared Transfer Protocol)

| Shared Feature | IBM Telco Source | Cell2Cell Source | Mapping / Alignment Rule |
|---|---|---|---|
| `tenure_months` | `tenure` (months, 0–72) | `MonthsInService` (months, 6–61) | Direct numeric alignment (months) |
| `monthly_bill` | `MonthlyCharges` | `MonthlyRevenue` | Direct numeric alignment; training-fold median imputation for Cell2Cell nulls |
| `estimated_total_spend` | `TotalCharges` (`0` when `tenure==0`) | `max(MonthlyRevenue, 0) × MonthsInService` | Derived cumulative spend alignment |
| `has_partner_mapped` | `Partner` (`Yes`/`No`) | `MaritalStatus` (`Yes`/`No`/`Unknown`) | `Unknown` mapped to explicit `Missing` category |
| `has_dependents_mapped` | `Dependents` (`Yes`/`No`) | `ChildrenInHH` (`Yes`/`No`) | Direct binary household indicator mapping |
| `senior_adult_mapped` | `SeniorCitizen` (`0`→`No`, `1`→`Yes`) | `AgeHH1 >= 60` (`<=0` or null→`Missing`) | Age threshold indicator alignment |

## 3. Leakage Removal & Survival Collinearity Guards
- **Removed identifiers**: `customerID` (IBM) and `CustomerID` (Cell2Cell) excluded from all feature matrices.
- **Removed direct retention-action proxies (Cell2Cell)**: `RetentionCalls, RetentionOffersAccepted, MadeCallToRetentionTeam` excluded from modelling (retained strictly in audit summary to motivate Component 4's offer response rate: 50.49% customer-level acceptance among retention calls).
- **Survival Covariate Exclusion (Spec 2)**: `tenure_band, charge_per_tenure_month, TotalCharges` (IBM) and `tenure_band` (Cell2Cell) are excluded from Cox PH covariates because `tenure` / `MonthsInService` is the survival duration variable.

## 4. Three-Step Modelling Alignment Protocol
1. Profile full overlap early (documented above).
2. Train and evaluate primary operational models within each dataset using full native features (IBM: 22 features; Cell2Cell: 56 features).
3. Evaluate bidirectional cross-dataset transfer (`IBM → Cell2Cell` and `Cell2Cell → IBM`) strictly on the 6 aligned shared features.