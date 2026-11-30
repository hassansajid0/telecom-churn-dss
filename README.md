# A Decision Support System for Telecom Customer Churn Prediction and Retention

## Setup & Execution

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run the full 5-component pipeline from raw data to artifacts, figures, model cards & unified tables
python -m src.pipeline.run_all

# 3. Run the automated verification suite (leakage, calibration, PH assumptions, XAI readability, UI fidelity & <3s load check)
pytest -v

# 4. Launch the Streamlit application
streamlit run app/streamlit_app.py
```

## Key Outputs & Documentation
- `docs/data_dictionary.md` — Column-level profile of IBM Telco (`7,043 × 21`) and Cell2Cell (`51,047 × 58`)
- `docs/alignment_issues.md` — Cross-dataset overlap analysis, category mapping, and proxy/collinearity exclusions
- `docs/schema_contract.md` — Week-3 shared interface schema connecting Components 1–5
- `docs/model_cards/` — Individual Model Cards for IBM Telco, Cell2Cell, and Cross-Dataset Transfer models
- `docs/nielsen_walkthrough.md` — Internal development-team walkthrough checklist against Nielsen's (1994) heuristics
- `artifacts/outputs/summary_metrics.json` — Master metrics, XAI agreement/readability, Cox PH checks, and cost-aware vs. naive savings
- `artifacts/figures/` — Precision–Recall curves, calibration diagrams, Kaplan–Meier plots, global SHAP bars, profit curves, and sensitivity heatmaps
