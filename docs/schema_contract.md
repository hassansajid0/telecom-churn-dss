# Week-3 Shared Output Schema Contract (Component 5 Integration)

Every downstream prediction record passed from Components 1–4 into the Streamlit decision support application must conform to the following contract (`src/common/schema.py`):

| Field | Type | Source Component | Description |
|---|---|---|---|
| `customer_id` | `string` | Component 1 (Sameed) | Unique customer identifier (`customerID` for IBM Telco, `CustomerID` for Cell2Cell). Stripped prior to model training. |
| `dataset` | `string` | Component 1 (Sameed) | Dataset identifier: `"ibm_telco"` or `"cell2cell"`. |
| `churn_probability` | `float` `[0, 1]` | Component 2 (Afzaal) | Post-hoc calibrated probability of churn from the selected best classifier. |
| `estimated_remaining_months` | `float` `>= 0` | Component 2 (Afzaal) | Conditional expected remaining months to churn from the Cox PH survival model given completed tenure. |
| `monthly_billing` | `float` `>= 0` | Component 1 (Sameed) | Monthly billing amount (`MonthlyCharges` or `MonthlyRevenue`). |
| `customer_value` | `float` `>= 0` | Component 4 (Tahir) | `monthly_billing * estimated_remaining_months`. |
| `top_reasons_json` | `JSON list` | Component 3 (David) | Top parent-level (one-hot recombined) feature drivers with `{feature, raw_value, contribution, direction}`. |
| `explanation_text` | `string` | Component 3 (David) | Associative plain-language explanation sentences (`Flesch Reading Ease > 60`). |
| `expected_saving` | `float` | Component 4 (Tahir) | Net expected retention saving under documented baseline parameters (`£5` contact, `£15` offer, `30%` success rate). |
| `offer_level` | `string` | Component 4 (Tahir) | One of `"No Contact"`, `"Light Offer"`, `"Premium Offer"`. |
| `urgency_tier` | `string` | Component 4 (Tahir) | Survival-adjusted urgency (`"High Urgency"`, `"Medium Urgency"`, `"Standard Urgency"`, `"Not Targeted"`). |
| `actual_churn` | `int` `{0, 1}` | Component 1 (Sameed) | Ground truth churn label reserved exclusively for held-out evaluation and the Performance screen. |
