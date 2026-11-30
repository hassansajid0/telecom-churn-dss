from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import (
    DEFAULT_CONTACT_COST,
    DEFAULT_NAIVE_THRESHOLD,
    DEFAULT_NEGLIGIBLE_SAVING,
    DEFAULT_OFFER_COST,
    DEFAULT_OFFER_SUCCESS_RATE,
    DEFAULT_PREMIUM_QUANTILE,
)


@dataclass(frozen=True)
class CostAssumptions:

    contact_cost: float = DEFAULT_CONTACT_COST
    offer_cost: float = DEFAULT_OFFER_COST
    offer_success_rate: float = DEFAULT_OFFER_SUCCESS_RATE
    negligible_saving_threshold: float = DEFAULT_NEGLIGIBLE_SAVING
    premium_quantile: float = DEFAULT_PREMIUM_QUANTILE
    premium_saving_cutoff: float | None = None


def compute_expected_saving(
    churn_probability: np.ndarray | pd.Series | float,
    monthly_billing: np.ndarray | pd.Series | float,
    expected_remaining_months: np.ndarray | pd.Series | float,
    assumptions: CostAssumptions = CostAssumptions(),
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(churn_probability, dtype=float)
    bill = np.maximum(np.asarray(monthly_billing, dtype=float), 0.0)
    months = np.maximum(np.asarray(expected_remaining_months, dtype=float), 0.0)

    customer_value = bill * months
    expected_saving = (
        (p * assumptions.offer_success_rate * customer_value)
        - assumptions.contact_cost
        - (p * assumptions.offer_success_rate * assumptions.offer_cost)
    )
    return customer_value, expected_saving


def assign_offer_levels(
    expected_saving: np.ndarray | pd.Series,
    assumptions: CostAssumptions = CostAssumptions(),
    premium_cutoff: float | None = None,
) -> tuple[np.ndarray, float]:
    savings = np.asarray(expected_saving, dtype=float)
    positive_mask = savings > assumptions.negligible_saving_threshold

    if premium_cutoff is not None:
        cutoff = float(premium_cutoff)
    elif assumptions.premium_saving_cutoff is not None:
        cutoff = float(assumptions.premium_saving_cutoff)
    elif positive_mask.any():
        cutoff = float(np.quantile(savings[positive_mask], assumptions.premium_quantile))
    else:
        cutoff = float("inf")

    offers = np.full(len(savings), "No Contact", dtype=object)
    light_mask = positive_mask & (savings < cutoff)
    premium_mask = positive_mask & (savings >= cutoff)
    offers[light_mask] = "Light Offer"
    offers[premium_mask] = "Premium Offer"
    return offers, cutoff


def assign_urgency_tier(
    estimated_remaining_months: np.ndarray | pd.Series,
    offer_level: np.ndarray | pd.Series,
) -> np.ndarray:
    months = np.asarray(estimated_remaining_months, dtype=float)
    offers = np.asarray(offer_level, dtype=object)

    urgency = np.full(len(months), "Not Targeted", dtype=object)
    targeted = offers != "No Contact"
    urgency[targeted & (months <= 3.0)] = "High Urgency"
    urgency[targeted & (months > 3.0) & (months <= 6.0)] = "Medium Urgency"
    urgency[targeted & (months > 6.0)] = "Standard Urgency"
    return urgency


def recommend_dataframe(
    df: pd.DataFrame,
    assumptions: CostAssumptions = CostAssumptions(),
    premium_cutoff: float | None = None,
) -> tuple[pd.DataFrame, float]:
    out = df.copy()
    cv, saving = compute_expected_saving(
        out["churn_probability"],
        out["monthly_billing"],
        out["estimated_remaining_months"],
        assumptions=assumptions,
    )
    offers, resolved_cutoff = assign_offer_levels(
        saving,
        assumptions=assumptions,
        premium_cutoff=premium_cutoff,
    )
    urgency = assign_urgency_tier(out["estimated_remaining_months"], offers)

    out["customer_value"] = np.round(cv, 2)
    out["expected_saving"] = np.round(saving, 2)
    out["offer_level"] = offers
    out["urgency_tier"] = urgency
    return out, resolved_cutoff


def evaluate_against_naive_baseline(
    df: pd.DataFrame,
    assumptions: CostAssumptions = CostAssumptions(),
    naive_threshold: float = DEFAULT_NAIVE_THRESHOLD,
) -> dict[str, Any]:
    _, saving = compute_expected_saving(
        df["churn_probability"],
        df["monthly_billing"],
        df["estimated_remaining_months"],
        assumptions=assumptions,
    )

    cost_aware_mask = saving > assumptions.negligible_saving_threshold
    naive_mask = df["churn_probability"].to_numpy(dtype=float) >= naive_threshold

    cost_aware_total = float(saving[cost_aware_mask].sum())
    naive_total = float(saving[naive_mask].sum())

    n_total = len(df)
    n_cost_aware = int(cost_aware_mask.sum())
    n_naive = int(naive_mask.sum())

    actual = df["actual_churn"].to_numpy(dtype=int) if "actual_churn" in df.columns else None
    cost_aware_churners_captured = int(actual[cost_aware_mask].sum()) if actual is not None else None
    naive_churners_captured = int(actual[naive_mask].sum()) if actual is not None else None

    return {
        "n_customers": n_total,
        "cost_aware_contacts": n_cost_aware,
        "cost_aware_contact_rate_pct": round(100.0 * n_cost_aware / max(n_total, 1), 2),
        "cost_aware_projected_saving": round(cost_aware_total, 2),
        "naive_threshold": naive_threshold,
        "naive_contacts": n_naive,
        "naive_contact_rate_pct": round(100.0 * n_naive / max(n_total, 1), 2),
        "naive_projected_saving": round(naive_total, 2),
        "incremental_saving_vs_naive": round(cost_aware_total - naive_total, 2),
        "incremental_saving_pct": round(
            100.0 * (cost_aware_total - naive_total) / max(abs(naive_total), 1e-9), 2
        ),
        "cost_aware_true_churners_targeted": cost_aware_churners_captured,
        "naive_true_churners_targeted": naive_churners_captured,
    }


def run_sensitivity_analysis(
    df: pd.DataFrame,
    contact_costs: list[float] | None = None,
    offer_costs: list[float] | None = None,
    success_rates: list[float] | None = None,
) -> pd.DataFrame:
    c_costs = contact_costs or [2.5, 5.0, 10.0]
    o_costs = offer_costs or [10.0, 15.0, 25.0, 40.0]
    rates = success_rates or [0.15, 0.25, 0.30, 0.40, 0.50]

    base_assumptions = CostAssumptions()
    _, base_saving = compute_expected_saving(
        df["churn_probability"],
        df["monthly_billing"],
        df["estimated_remaining_months"],
        assumptions=base_assumptions,
    )
    base_rank = pd.Series(base_saving)

    rows: list[dict[str, Any]] = []
    for cc in c_costs:
        for oc in o_costs:
            for sr in rates:
                assump = CostAssumptions(
                    contact_cost=cc,
                    offer_cost=oc,
                    offer_success_rate=sr,
                )
                comp = evaluate_against_naive_baseline(df, assumptions=assump)
                _, var_saving = compute_expected_saving(
                    df["churn_probability"],
                    df["monthly_billing"],
                    df["estimated_remaining_months"],
                    assumptions=assump,
                )
                spearman = float(base_rank.corr(pd.Series(var_saving), method="spearman"))
                rows.append({
                    "contact_cost": cc,
                    "offer_cost": oc,
                    "offer_success_rate": sr,
                    "cost_aware_contacts": comp["cost_aware_contacts"],
                    "cost_aware_projected_saving": comp["cost_aware_projected_saving"],
                    "naive_projected_saving": comp["naive_projected_saving"],
                    "incremental_saving_vs_naive": comp["incremental_saving_vs_naive"],
                    "rank_spearman_vs_baseline": round(spearman, 4),
                })

    return pd.DataFrame(rows)
