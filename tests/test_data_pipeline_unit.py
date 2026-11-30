import pandas as pd

from src.common.config import DATASET_CELL2CELL, DATASET_IBM
from src.data_pipeline.prepare import (
    C2C_LEAKAGE_PROXY_COLS,
    SHARED_CAT_COLS,
    SHARED_FEATURE_COLS,
    SHARED_NUMERIC_COLS,
    build_encoded_to_parent_map,
    build_shared_feature_table,
    clean_cell2cell,
    clean_ibm_telco,
    make_preprocessor,
)


def test_ibm_cleaning_totalcharges_blank_rule():
    raw = pd.DataFrame({
        "customerID": ["A1", "A2"],
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "No"],
        "tenure": [0, 12],
        "PhoneService": ["Yes", "Yes"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["Yes", "No"],
        "OnlineBackup": ["No", "No"],
        "DeviceProtection": ["No", "No"],
        "TechSupport": ["No", "No"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "No"],
        "Contract": ["Month-to-month", "One year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check"],
        "MonthlyCharges": [40.0, 80.0],
        "TotalCharges": [" ", "960.0"],
        "Churn": ["No", "Yes"],
    })
    clean, num_cols, cat_cols = clean_ibm_telco(raw)
    assert clean.loc[0, "TotalCharges"] == 0.0
    assert clean.loc[1, "TotalCharges"] == 960.0
    assert clean.loc[0, "SeniorCitizen"] == "No"
    assert clean.loc[1, "SeniorCitizen"] == "Yes"
    assert "Contract" in cat_cols
    assert "tenure" in num_cols


def test_cell2cell_proxy_removal_and_shared_projection():
    raw = pd.DataFrame({
        "CustomerID": ["1001", "1002"],
        "Churn": ["No", "Yes"],
        "MonthlyRevenue": [50.0, None],
        "MonthlyMinutes": [200.0, 400.0],
        "DroppedCalls": [2.0, 5.0],
        "BlockedCalls": [1.0, 2.0],
        "OutboundCalls": [20.0, 10.0],
        "InboundCalls": [10.0, 5.0],
        "MonthsInService": [12, 24],
        "AgeHH1": [35.0, 64.0],
        "ChildrenInHH": ["No", "Yes"],
        "MaritalStatus": ["No", "Unknown"],
        "RetentionCalls": [0, 1],
        "RetentionOffersAccepted": [0, 1],
        "MadeCallToRetentionTeam": ["No", "Yes"],
    })
    clean, _, _, stats = clean_cell2cell(raw)
    for col in C2C_LEAKAGE_PROXY_COLS:
        assert col not in clean.columns
    assert stats["customers_with_retention_calls"] == 1
    assert stats["offer_acceptance_rate_per_called_customer_pct"] == 100.0

    shared = build_shared_feature_table(clean, DATASET_CELL2CELL)
    for col in SHARED_FEATURE_COLS:
        assert col in shared.columns
    assert shared.loc[1, "senior_adult_mapped"] == "Yes"
    assert shared.loc[1, "has_partner_mapped"] == "Missing"

    prep = make_preprocessor(SHARED_NUMERIC_COLS, SHARED_CAT_COLS, rare_min_freq=None)
    prep.fit(shared[SHARED_FEATURE_COLS])
    mapping = build_encoded_to_parent_map(prep)
    assert set(mapping.values()).issubset(set(SHARED_FEATURE_COLS))
