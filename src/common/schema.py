from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd

OFFER_LEVELS = ("No Contact", "Light Offer", "Premium Offer")
URGENCY_TIERS = ("High Urgency", "Medium Urgency", "Standard Urgency", "Not Targeted")

UNIFIED_REQUIRED_COLUMNS = [
    "customer_id",
    "dataset",
    "churn_probability",
    "estimated_remaining_months",
    "monthly_billing",
    "customer_value",
    "top_reasons_json",
    "explanation_text",
    "expected_saving",
    "offer_level",
    "urgency_tier",
    "actual_churn",
]


@dataclass
class UnifiedCustomerRecord:

    customer_id: str
    dataset: str
    churn_probability: float
    estimated_remaining_months: float
    monthly_billing: float
    customer_value: float
    top_reasons_json: str
    explanation_text: str
    expected_saving: float
    offer_level: str
    urgency_tier: str
    actual_churn: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_unified_records(df: pd.DataFrame) -> None:
    missing = [col for col in UNIFIED_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Unified records missing required columns: {missing}")

    if df.empty:
        raise ValueError("Unified records DataFrame is empty.")

    if df[UNIFIED_REQUIRED_COLUMNS].isna().any().any():
        null_cols = df[UNIFIED_REQUIRED_COLUMNS].columns[df[UNIFIED_REQUIRED_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Unified records contain unexpected nulls in: {null_cols}")

    if not ((df["churn_probability"] >= 0.0) & (df["churn_probability"] <= 1.0)).all():
        raise ValueError("churn_probability values must lie within [0.0, 1.0].")

    if not (df["estimated_remaining_months"] >= 0.0).all():
        raise ValueError("estimated_remaining_months must be non-negative.")

    invalid_offers = set(df["offer_level"].unique()) - set(OFFER_LEVELS)
    if invalid_offers:
        raise ValueError(f"Unexpected offer_level values: {invalid_offers}")

    invalid_urgency = set(df["urgency_tier"].unique()) - set(URGENCY_TIERS)
    if invalid_urgency:
        raise ValueError(f"Unexpected urgency_tier values: {invalid_urgency}")

    for idx, val in df["top_reasons_json"].head(25).items():
        parsed = json.loads(val)
        if not isinstance(parsed, list):
            raise ValueError(f"Row {idx} top_reasons_json is not a JSON list.")
