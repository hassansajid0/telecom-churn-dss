from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.explanations.explainer import (
    aggregate_encoded_contributions,
    build_shap_explainer,
    compute_shap_matrix,
)
from src.explanations.nlg import generate_plain_explanation
from src.modelling.classifiers import CalibratedPipelineBundle
from src.modelling.survival import predict_conditional_remaining_months
from src.recommendations.engine import (
    CostAssumptions,
    assign_offer_levels,
    assign_urgency_tier,
    compute_expected_saving,
)


def prepare_single_cox_row(
    raw_row_df: pd.DataFrame,
    cox_covariate_cols: list[str],
    cox_train_stats: dict[str, Any],
) -> pd.DataFrame:
    num_medians: dict[str, float] = cox_train_stats.get("num_medians", {})
    num_means: dict[str, float] = cox_train_stats["num_means"]
    num_stds: dict[str, float] = cox_train_stats["num_stds"]
    cat_cols: list[str] = cox_train_stats["cat_cols"]

    row = raw_row_df.iloc[0]
    vec: dict[str, float] = {}
    for col in cox_covariate_cols:
        if "__" in col:
            parent, level = col.split("__", 1)
            if parent in cat_cols and parent in raw_row_df.columns:
                vec[col] = 1.0 if str(row[parent]) == level else 0.0
            else:
                vec[col] = 0.0
        else:
            val = pd.to_numeric(row.get(col, num_medians.get(col, num_means.get(col, 0.0))), errors="coerce")
            if pd.isna(val):
                val = num_medians.get(col, num_means.get(col, 0.0))
            std = num_stds.get(col, 1.0) or 1.0
            vec[col] = (float(val) - num_means.get(col, 0.0)) / std

    return pd.DataFrame([vec], columns=cox_covariate_cols)


def score_single_customer_what_if(
    edited_raw_row: pd.DataFrame,
    bundle: CalibratedPipelineBundle,
    cph: Any,
    cox_covariate_cols: list[str],
    cox_train_stats: dict[str, Any],
    duration_col: str,
    monthly_bill: float,
    shap_explainer: Any,
    assumptions: CostAssumptions,
    premium_cutoff: float,
) -> dict[str, Any]:
    prob = float(bundle.predict_calibrated_proba(edited_raw_row)[0])

    cox_row = prepare_single_cox_row(edited_raw_row, cox_covariate_cols, cox_train_stats)
    tenure_val = pd.to_numeric(edited_raw_row[duration_col].iloc[0], errors="coerce")
    tenure_val = 0.0 if pd.isna(tenure_val) else float(tenure_val)
    rem_months = float(predict_conditional_remaining_months(cph, cox_row, np.array([tenure_val]))[0])

    X_enc = bundle.preprocessor.transform(edited_raw_row[bundle.feature_names_raw])
    if hasattr(X_enc, "toarray"):
        X_enc = X_enc.toarray()
    encoded_names = list(bundle.preprocessor.get_feature_names_out())

    shap_vec = compute_shap_matrix(shap_explainer, X_enc, model_type=bundle.model_name)[0]
    reasons = aggregate_encoded_contributions(
        shap_vec,
        encoded_feature_names=encoded_names,
        encoded_to_parent=bundle.encoded_to_parent,
        raw_row=edited_raw_row.iloc[0],
    )[:5]
    explanation_text = generate_plain_explanation(reasons, churn_probability=prob, max_items=3)

    cv, saving = compute_expected_saving(
        churn_probability=prob,
        monthly_billing=monthly_bill,
        expected_remaining_months=rem_months,
        assumptions=assumptions,
    )
    offers, _ = assign_offer_levels(np.array([float(saving)]), assumptions=assumptions, premium_cutoff=premium_cutoff)
    offer = str(offers[0])
    urgency = str(assign_urgency_tier(np.array([rem_months]), np.array([offer]))[0])

    return {
        "churn_probability": round(prob, 4),
        "estimated_remaining_months": round(rem_months, 2),
        "monthly_billing": round(float(monthly_bill), 2),
        "customer_value": round(float(cv), 2),
        "top_reasons": reasons,
        "explanation_text": explanation_text,
        "expected_saving": round(float(saving), 2),
        "offer_level": offer,
        "urgency_tier": urgency,
    }
