import pandas as pd
import pytest

from src.recommendations.engine import (
    CostAssumptions,
    assign_offer_levels,
    compute_expected_saving,
    evaluate_against_naive_baseline,
    recommend_dataframe,
)
from src.explanations.nlg import (
    check_sentence_faithfulness,
    generate_plain_explanation,
    score_flesch_reading_ease,
)


def test_expected_saving_formula_exact():
    assumptions = CostAssumptions(contact_cost=5.0, offer_cost=15.0, offer_success_rate=0.30)
    cv, saving = compute_expected_saving(
        churn_probability=0.80,
        monthly_billing=50.0,
        expected_remaining_months=10.0,
        assumptions=assumptions,
    )
    assert float(cv) == pytest.approx(500.0)
    assert float(saving) == pytest.approx(111.4)


def test_offer_bands_and_baseline_comparison():
    df = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4"],
        "churn_probability": [0.90, 0.55, 0.40, 0.05],
        "monthly_billing": [90.0, 20.0, 100.0, 15.0],
        "estimated_remaining_months": [2.0, 1.0, 12.0, 6.0],
        "actual_churn": [1, 0, 1, 0],
    })
    rec, _ = recommend_dataframe(df, assumptions=CostAssumptions())
    assert rec.loc[rec["customer_id"] == "C2", "offer_level"].iloc[0] == "No Contact"
    assert rec.loc[rec["customer_id"] == "C4", "offer_level"].iloc[0] == "No Contact"
    assert rec.loc[rec["customer_id"] == "C3", "offer_level"].iloc[0] in {"Light Offer", "Premium Offer"}
    assert rec.loc[rec["customer_id"] == "C1", "urgency_tier"].iloc[0] in {"High Urgency", "Not Targeted"}

    comp = evaluate_against_naive_baseline(df)
    assert comp["cost_aware_projected_saving"] > comp["naive_projected_saving"]


def test_nlg_faithfulness_and_readability():
    reasons = [
        {"feature": "Contract", "raw_value": "Month-to-month", "contribution": 0.42},
        {"feature": "MonthlyCharges", "raw_value": 95.5, "contribution": 0.28},
        {"feature": "tenure", "raw_value": 48, "contribution": -0.35},
    ]
    text = generate_plain_explanation(reasons, churn_probability=0.72)
    assert check_sentence_faithfulness(text, reasons)
    assert score_flesch_reading_ease(text) > 60.0
