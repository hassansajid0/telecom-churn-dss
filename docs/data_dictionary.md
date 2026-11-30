# Data Dictionary — IBM Telco & Cell2Cell Datasets

Generated automatically from untouched raw CSV files in `data/raw/`.

- **IBM Telco Customer Churn**: 7,043 rows × 21 columns (duplicate rows: 0)
- **Cell2Cell Telecom Churn**: 51,047 rows × 58 columns (duplicate rows: 0)

## 1. IBM Telco Customer Churn (`ibm_telco_churn.csv`)

| Column | Raw Dtype | Kind | Missing / Blank | Missing % | Unique | Summary / Top Values |
|---|---|---|---:|---:|---:|---|
| `customerID` | `object` | categorical_or_text | 0 | 0.00% | 7043 | 3186-AJIEK (1); 7590-VHVEG (1); 5575-GNVDE (1); 8775-CEBBJ (1) |
| `gender` | `object` | categorical_or_text | 0 | 0.00% | 2 | Male (3555); Female (3488) |
| `SeniorCitizen` | `int64` | numeric | 0 | 0.00% | 2 | min=0.00, med=0.00, mean=0.16, max=1.00 |
| `Partner` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (3641); Yes (3402) |
| `Dependents` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (4933); Yes (2110) |
| `tenure` | `int64` | numeric | 0 | 0.00% | 73 | min=0.00, med=29.00, mean=32.37, max=72.00 |
| `PhoneService` | `object` | categorical_or_text | 0 | 0.00% | 2 | Yes (6361); No (682) |
| `MultipleLines` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (3390); Yes (2971); No phone service (682) |
| `InternetService` | `object` | categorical_or_text | 0 | 0.00% | 3 | Fiber optic (3096); DSL (2421); No (1526) |
| `OnlineSecurity` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (3498); Yes (2019); No internet service (1526) |
| `OnlineBackup` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (3088); Yes (2429); No internet service (1526) |
| `DeviceProtection` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (3095); Yes (2422); No internet service (1526) |
| `TechSupport` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (3473); Yes (2044); No internet service (1526) |
| `StreamingTV` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (2810); Yes (2707); No internet service (1526) |
| `StreamingMovies` | `object` | categorical_or_text | 0 | 0.00% | 3 | No (2785); Yes (2732); No internet service (1526) |
| `Contract` | `object` | categorical_or_text | 0 | 0.00% | 3 | Month-to-month (3875); Two year (1695); One year (1473) |
| `PaperlessBilling` | `object` | categorical_or_text | 0 | 0.00% | 2 | Yes (4171); No (2872) |
| `PaymentMethod` | `object` | categorical_or_text | 0 | 0.00% | 4 | Electronic check (2365); Mailed check (1612); Bank transfer (automatic) (1544); Credit card (automatic) (1522) |
| `MonthlyCharges` | `float64` | numeric | 0 | 0.00% | 1585 | min=18.25, med=70.35, mean=64.76, max=118.75 |
| `TotalCharges` | `object` | categorical_or_text | 11 | 0.16% | 6531 | 20.2 (11);   (11); 19.75 (9); 19.65 (8) |
| `Churn` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (5174); Yes (1869) |

## 2. Cell2Cell Telecom Churn (`cell2cell_churn.csv`)

| Column | Raw Dtype | Kind | Missing / Blank | Missing % | Unique | Summary / Top Values |
|---|---|---|---:|---:|---:|---|
| `CustomerID` | `int64` | numeric | 0 | 0.00% | 51047 | min=3000002.00, med=3201534.00, mean=3201956.88, max=3399994.00 |
| `Churn` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (36336); Yes (14711) |
| `MonthlyRevenue` | `float64` | numeric | 156 | 0.31% | 12665 | min=-6.17, med=48.46, mean=58.83, max=1223.38 |
| `MonthlyMinutes` | `float64` | numeric | 156 | 0.31% | 2719 | min=0.00, med=366.00, mean=525.65, max=7359.00 |
| `TotalRecurringCharge` | `float64` | numeric | 156 | 0.31% | 214 | min=-11.00, med=45.00, mean=46.83, max=400.00 |
| `DirectorAssistedCalls` | `float64` | numeric | 156 | 0.31% | 146 | min=0.00, med=0.25, mean=0.90, max=159.39 |
| `OverageMinutes` | `float64` | numeric | 156 | 0.31% | 746 | min=0.00, med=3.00, mean=40.03, max=4321.00 |
| `RoamingCalls` | `float64` | numeric | 156 | 0.31% | 530 | min=0.00, med=0.00, mean=1.24, max=1112.40 |
| `PercChangeMinutes` | `float64` | numeric | 367 | 0.72% | 2262 | min=-3875.00, med=-5.00, mean=-11.55, max=5192.00 |
| `PercChangeRevenues` | `float64` | numeric | 367 | 0.72% | 2899 | min=-1107.70, med=-0.30, mean=-1.19, max=2483.50 |
| `DroppedCalls` | `float64` | numeric | 0 | 0.00% | 285 | min=0.00, med=3.00, mean=6.01, max=221.70 |
| `BlockedCalls` | `float64` | numeric | 0 | 0.00% | 373 | min=0.00, med=1.00, mean=4.09, max=384.30 |
| `UnansweredCalls` | `float64` | numeric | 0 | 0.00% | 840 | min=0.00, med=16.30, mean=28.29, max=848.70 |
| `CustomerCareCalls` | `float64` | numeric | 0 | 0.00% | 185 | min=0.00, med=0.00, mean=1.87, max=327.30 |
| `ThreewayCalls` | `float64` | numeric | 0 | 0.00% | 78 | min=0.00, med=0.00, mean=0.30, max=66.00 |
| `ReceivedCalls` | `float64` | numeric | 0 | 0.00% | 6121 | min=0.00, med=52.80, mean=114.80, max=2692.40 |
| `OutboundCalls` | `float64` | numeric | 0 | 0.00% | 787 | min=0.00, med=13.70, mean=25.38, max=644.30 |
| `InboundCalls` | `float64` | numeric | 0 | 0.00% | 472 | min=0.00, med=2.00, mean=8.18, max=519.30 |
| `PeakCallsInOut` | `float64` | numeric | 0 | 0.00% | 1839 | min=0.00, med=62.00, mean=90.55, max=2090.70 |
| `OffPeakCallsInOut` | `float64` | numeric | 0 | 0.00% | 1669 | min=0.00, med=35.70, mean=67.65, max=1474.70 |
| `DroppedBlockedCalls` | `float64` | numeric | 0 | 0.00% | 447 | min=0.00, med=5.30, mean=10.16, max=411.70 |
| `CallForwardingCalls` | `float64` | numeric | 0 | 0.00% | 31 | min=0.00, med=0.00, mean=0.01, max=81.30 |
| `CallWaitingCalls` | `float64` | numeric | 0 | 0.00% | 223 | min=0.00, med=0.30, mean=1.84, max=212.70 |
| `MonthsInService` | `int64` | numeric | 0 | 0.00% | 56 | min=6.00, med=16.00, mean=18.76, max=61.00 |
| `UniqueSubs` | `int64` | numeric | 0 | 0.00% | 15 | min=1.00, med=1.00, mean=1.53, max=196.00 |
| `ActiveSubs` | `int64` | numeric | 0 | 0.00% | 12 | min=0.00, med=1.00, mean=1.35, max=53.00 |
| `ServiceArea` | `object` | categorical_or_text | 24 | 0.05% | 747 | NYCBRO917 (1684); HOUHOU281 (1510); DALDAL214 (1498); NYCMAN917 (1182) |
| `Handsets` | `float64` | numeric | 1 | 0.00% | 23 | min=1.00, med=1.00, mean=1.81, max=24.00 |
| `HandsetModels` | `float64` | numeric | 1 | 0.00% | 13 | min=1.00, med=1.00, mean=1.56, max=15.00 |
| `CurrentEquipmentDays` | `float64` | numeric | 1 | 0.00% | 1438 | min=-5.00, med=329.00, mean=380.55, max=1812.00 |
| `AgeHH1` | `float64` | numeric | 909 | 1.78% | 43 | min=0.00, med=36.00, mean=31.34, max=99.00 |
| `AgeHH2` | `float64` | numeric | 909 | 1.78% | 43 | min=0.00, med=0.00, mean=21.14, max=99.00 |
| `ChildrenInHH` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (38679); Yes (12368) |
| `HandsetRefurbished` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (43956); Yes (7091) |
| `HandsetWebCapable` | `object` | categorical_or_text | 0 | 0.00% | 2 | Yes (46046); No (5001) |
| `TruckOwner` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (41524); Yes (9523) |
| `RVOwner` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (46894); Yes (4153) |
| `Homeownership` | `object` | categorical_or_text | 0 | 0.00% | 2 | Known (33987); Unknown (17060) |
| `BuysViaMailOrder` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (32596); Yes (18451) |
| `RespondsToMailOffers` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (31821); Yes (19226) |
| `OptOutMailings` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (50295); Yes (752) |
| `NonUSTravel` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (48168); Yes (2879) |
| `OwnsComputer` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (41583); Yes (9464) |
| `HasCreditCard` | `object` | categorical_or_text | 0 | 0.00% | 2 | Yes (34503); No (16544) |
| `RetentionCalls` | `int64` | numeric | 0 | 0.00% | 5 | min=0.00, med=0.00, mean=0.04, max=4.00 |
| `RetentionOffersAccepted` | `int64` | numeric | 0 | 0.00% | 4 | min=0.00, med=0.00, mean=0.02, max=3.00 |
| `NewCellphoneUser` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (41223); Yes (9824) |
| `NotNewCellphoneUser` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (44012); Yes (7035) |
| `ReferralsMadeBySubscriber` | `int64` | numeric | 0 | 0.00% | 13 | min=0.00, med=0.00, mean=0.05, max=35.00 |
| `IncomeGroup` | `int64` | numeric | 0 | 0.00% | 10 | min=0.00, med=5.00, mean=4.32, max=9.00 |
| `OwnsMotorcycle` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (50368); Yes (679) |
| `AdjustmentsToCreditRating` | `int64` | numeric | 0 | 0.00% | 15 | min=0.00, med=0.00, mean=0.05, max=25.00 |
| `HandsetPrice` | `object` | categorical_or_text | 0 | 0.00% | 16 | Unknown (28982); 30 (7328); 150 (4115); 130 (2105) |
| `MadeCallToRetentionTeam` | `object` | categorical_or_text | 0 | 0.00% | 2 | No (49302); Yes (1745) |
| `CreditRating` | `object` | categorical_or_text | 0 | 0.00% | 7 | 2-High (18993); 1-Highest (8522); 3-Good (8410); 5-Low (6499) |
| `PrizmCode` | `object` | categorical_or_text | 0 | 0.00% | 4 | Other (24655); Suburban (16378); Town (7589); Rural (2425) |
| `Occupation` | `object` | categorical_or_text | 0 | 0.00% | 8 | Other (37637); Professional (8755); Crafts (1519); Clerical (986) |
| `MaritalStatus` | `object` | categorical_or_text | 0 | 0.00% | 3 | Unknown (19700); Yes (18651); No (12696) |
