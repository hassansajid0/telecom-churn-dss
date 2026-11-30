from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common.app_loader import (
    figure_path,
    load_benchmark_table,
    load_cross_dataset_table,
    load_raw_test_features,
    load_serving_bundle,
    load_summary_metrics,
    load_unified_test_table,
    lookup_customer_record,
)
from src.common.config import (
    DATASET_CELL2CELL,
    DATASET_IBM,
    DATASET_LABELS,
    DEFAULT_CONTACT_COST,
    DEFAULT_NAIVE_THRESHOLD,
    DEFAULT_NEGLIGIBLE_SAVING,
    DEFAULT_OFFER_COST,
    DEFAULT_OFFER_SUCCESS_RATE,
    DEFAULT_PREMIUM_QUANTILE,
)
from src.explanations.nlg import FEATURE_PLAIN_LABELS
from src.recommendations.engine import (
    CostAssumptions,
    evaluate_against_naive_baseline,
    recommend_dataframe,
)

st.set_page_config(
    page_title="Telecom Churn Retention Workbench",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
        --bg: #f5f7fa;
        --surface: #ffffff;
        --surface-raised: #eceff4;
        --hairline: rgba(17, 24, 39, 0.09);
        --hairline-strong: rgba(17, 24, 39, 0.16);
        --text-primary: #111827;
        --text-secondary: #4b5565;
        --text-muted: #6b7487;
        --accent: #0b5cad;
        --accent-ink: #08478a;
        --accent-soft: #ebf3fc;
        --pos: #15803d;
        --pos-soft: #ecfdf3;
        --warn: #a16207;
        --warn-soft: #fefce8;
        --neg: #b91c1c;
        --neg-soft: #fef2f2;
        --ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    html, body, [class*="css"], .stApp {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text-primary);
        background-color: var(--bg);
    }

    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none !important;
    }

    .block-container {
        padding-top: 20px;
        padding-bottom: 24px;
        padding-left: 28px;
        padding-right: 28px;
        max-width: 1400px;
    }

    .wb-header {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        padding-bottom: 12px;
        margin-bottom: 16px;
        border-bottom: 1px solid var(--hairline);
    }
    .wb-title {
        font-size: 24px;
        font-weight: 500;
        line-height: 1.2;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.01em;
    }
    .wb-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        color: var(--text-muted);
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .wb-dot {
        width: 7px;
        height: 7px;
        border-radius: 99px;
        background-color: var(--pos);
        display: inline-block;
    }

    div[data-testid="stRadio"] > div {
        gap: 8px;
        background: var(--surface-raised);
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--hairline);
        display: inline-flex;
        width: auto;
    }
    div[data-testid="stRadio"] label {
        padding: 6px 14px;
        border-radius: 6px;
        font-size: 14px;
        font-weight: 500;
        color: var(--text-secondary);
        transition: background-color 150ms var(--ease), color 150ms var(--ease);
    }
    div[data-testid="stRadio"] label[data-checked="true"],
    div[data-testid="stRadio"] label:has(input:checked) {
        background: var(--surface);
        color: var(--text-primary);
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.06);
    }

    .context-strip {
        display: flex;
        align-items: center;
        gap: 16px;
        font-size: 13px;
        color: var(--text-secondary);
        margin: 8px 0 16px 0;
    }
    .mono-chip {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        background: var(--surface-raised);
        color: var(--text-primary);
        padding: 2px 8px;
        border-radius: 6px;
        border: 1px solid var(--hairline);
    }

    .triad-card {
        background: var(--surface);
        border: 1px solid var(--hairline);
        border-radius: 12px;
        padding: 20px;
        min-height: 256px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .triad-label {
        font-size: 13px;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .triad-figure-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 12px;
    }
    .triad-figure {
        font-size: 32px;
        font-weight: 500;
        line-height: 1.05;
        color: var(--text-primary);
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
    .status-tag {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 500;
        line-height: 1.3;
        border: 1px solid transparent;
    }
    .tag-high {background: var(--neg-soft); color: var(--neg); border-color: rgba(185, 28, 28, 0.16);}
    .tag-mid {background: var(--warn-soft); color: var(--warn); border-color: rgba(161, 98, 7, 0.18);}
    .tag-low {background: var(--pos-soft); color: var(--pos); border-color: rgba(21, 128, 61, 0.16);}
    .tag-prem {background: var(--accent-soft); color: var(--accent-ink); border-color: rgba(11, 92, 173, 0.18);}
    .tag-light {background: var(--warn-soft); color: var(--warn); border-color: rgba(161, 98, 7, 0.18);}
    .tag-none {background: var(--surface-raised); color: var(--text-secondary); border-color: var(--hairline);}

    .horizon-wrap {
        margin: 4px 0 10px 0;
    }
    .horizon-meta {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: var(--text-secondary);
        margin-bottom: 6px;
        font-variant-numeric: tabular-nums;
    }
    .horizon-track {
        height: 6px;
        border-radius: 4px;
        background: var(--surface-raised);
        overflow: hidden;
        display: flex;
    }
    .horizon-past {
        background: #94a3b8;
        height: 100%;
    }
    .horizon-rem {
        background: var(--accent);
        height: 100%;
    }

    .card-kv {
        font-size: 13px;
        color: var(--text-secondary);
        line-height: 1.5;
        font-variant-numeric: tabular-nums;
        border-top: 1px solid var(--hairline);
        padding-top: 10px;
        margin-top: 8px;
    }
    .card-kv strong {
        color: var(--text-primary);
        font-weight: 500;
    }

    .nlg-prose {
        font-size: 14px;
        line-height: 1.55;
        color: var(--text-primary);
        margin-bottom: 12px;
    }
    .driver-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        padding: 4px 0;
        font-size: 13px;
        border-top: 1px solid var(--hairline);
    }
    .driver-left {
        display: flex;
        align-items: center;
        gap: 8px;
        color: var(--text-primary);
        min-width: 0;
    }
    .driver-val {
        color: var(--text-secondary);
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        white-space: nowrap;
    }

    .caveat-line {
        font-size: 12px;
        color: var(--text-muted);
        margin: 12px 0 16px 0;
        padding: 8px 12px;
        background: var(--surface-raised);
        border-radius: 8px;
        border: 1px solid var(--hairline);
        line-height: 1.45;
    }

    .stat-card {
        background: var(--surface);
        border: 1px solid var(--hairline);
        border-radius: 12px;
        padding: 16px 20px;
        min-height: 116px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
    }
    .stat-label {
        font-size: 12px;
        color: var(--text-secondary);
        margin-bottom: 6px;
    }
    .stat-value {
        font-size: 28px;
        font-weight: 500;
        line-height: 1.1;
        color: var(--text-primary);
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
    .stat-delta {
        font-size: 12px;
        color: var(--text-muted);
        margin-top: 6px;
        font-variant-numeric: tabular-nums;
    }
    .stat-delta.pos {color: var(--pos); font-weight: 500;}
    .stat-delta.accent {color: var(--accent); font-weight: 500;}

    .stButton > button {
        border-radius: 8px;
        height: 36px;
        font-size: 14px;
        font-weight: 500;
        transition: background-color 150ms var(--ease), border-color 150ms var(--ease);
    }
    .stButton > button[kind="primary"] {
        background-color: var(--accent);
        border-color: var(--accent);
        color: #ffffff;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--accent-ink);
        border-color: var(--accent-ink);
    }

    button[data-baseweb="tab"] {
        font-size: 14px;
        font-weight: 500;
        color: var(--text-secondary);
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SVG_ACTIVITY = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
SVG_TEXT = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'
SVG_TAG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/><path d="M7 7h.01"/></svg>'
SVG_UP = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#b91c1c" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17 17 7"/><path d="M7 7h10v10"/></svg>'
SVG_DOWN = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#15803d" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m7 7 10 10"/><path d="M17 7v10H7"/></svg>'


@st.cache_data(show_spinner=False)
def get_summary_metrics() -> dict:
    return load_summary_metrics()


@st.cache_data(show_spinner=False)
def get_unified_table(dataset_name: str) -> pd.DataFrame:
    return load_unified_test_table(dataset_name)


@st.cache_data(show_spinner=False)
def get_raw_test_table(dataset_name: str) -> pd.DataFrame:
    return load_raw_test_features(dataset_name)


@st.cache_data(show_spinner=False)
def get_benchmarks(dataset_name: str) -> pd.DataFrame:
    return load_benchmark_table(dataset_name)


@st.cache_data(show_spinner=False)
def get_cross_benchmarks() -> pd.DataFrame:
    return load_cross_dataset_table()


@st.cache_resource(show_spinner=False)
def get_serving_bundle(dataset_name: str) -> dict:
    return load_serving_bundle(dataset_name)


def _risk_tag(prob: float) -> str:
    if prob >= 0.50:
        return '<span class="status-tag tag-high">High risk</span>'
    if prob >= 0.25:
        return '<span class="status-tag tag-mid">Moderate risk</span>'
    return '<span class="status-tag tag-low">Low risk</span>'


def _offer_tag(offer: str) -> str:
    if offer == "Premium Offer":
        return '<span class="status-tag tag-prem">Premium Offer</span>'
    if offer == "Light Offer":
        return '<span class="status-tag tag-light">Light Offer</span>'
    return '<span class="status-tag tag-none">No Contact</span>'


def _friendly_feature_name(feat: str) -> str:
    if feat in {"tenure", "MonthsInService", "tenure_months"}:
        return "Customer tenure"
    label = FEATURE_PLAIN_LABELS.get(feat, feat.replace("_", " ").lower())
    return label[:1].upper() + label[1:]


def _fmt_gbp(val: float, decimals: int = 2) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}£{abs(val):,.{decimals}f}"


def _format_driver_rows(reasons: list[dict]) -> str:
    rows_html = []
    for r in reasons[:3]:
        is_up = float(r["contribution"]) > 0
        icon = SVG_UP if is_up else SVG_DOWN
        effect = "Raises risk" if is_up else "Lowers risk"
        fname = _friendly_feature_name(str(r["feature"]))
        raw_val = r.get("raw_value")
        if raw_val is None or str(raw_val).strip() == "":
            val_txt = "-"
        elif isinstance(raw_val, float):
            val_txt = f"{raw_val:.1f}" if not raw_val.is_integer() else str(int(raw_val))
        else:
            val_txt = str(raw_val)
        rows_html.append(
            f'<div class="driver-row">'
            f'<div class="driver-left"><span style="display:inline-flex;width:16px;">{icon}</span>'
            f'<span>{fname}</span></div>'
            f'<span class="driver-val">{val_txt} · {effect}</span>'
            f"</div>"
        )
    return "".join(rows_html)


def render_customer_lookup_screen() -> None:
    col_ds, col_pick, col_search = st.columns([1.3, 2.0, 1.4], gap="medium")
    with col_ds:
        dataset_name = st.selectbox(
            "Dataset",
            options=[DATASET_IBM, DATASET_CELL2CELL],
            format_func=lambda k: DATASET_LABELS[k],
            key="lookup_dataset",
        )

    unified_df = get_unified_table(dataset_name)
    raw_test_df = get_raw_test_table(dataset_name)
    summary = get_summary_metrics()
    ds_info = summary["within_dataset"][dataset_name]

    ordered_ids = (
        unified_df.sort_values("expected_saving", ascending=False)["customer_id"]
        .astype(str)
        .tolist()
    )
    with col_pick:
        selected_id = st.selectbox(
            "Customer (ranked by expected saving)",
            options=ordered_ids,
            index=0,
            key=f"select_cid_{dataset_name}",
        )
    with col_search:
        typed_id = st.text_input(
            "Lookup by ID",
            value="",
            placeholder="Customer ID",
            key=f"search_cid_{dataset_name}",
        )

    active_id = typed_id.strip() if typed_id.strip() else selected_id
    record, raw_row_df, err_msg = lookup_customer_record(unified_df, raw_test_df, active_id)

    if err_msg is not None or record is None or raw_row_df is None:
        st.warning(err_msg or "Customer record unavailable.")
        return

    what_if_key = f"what_if_result_{dataset_name}_{active_id}"
    display_rec = st.session_state.get(what_if_key, record)
    is_simulated = what_if_key in st.session_state

    mode_label = (
        "Simulated What-If Estimate"
        if is_simulated
        else f"Held-out record ({ds_info['selected_model']}, calibrated)"
    )

    tenure_col = "tenure" if dataset_name == DATASET_IBM else "MonthsInService"
    completed_months = float(pd.to_numeric(raw_row_df[tenure_col].iloc[0], errors="coerce") or 0.0)
    if is_simulated and "what_if_tenure" in st.session_state:
        completed_months = float(st.session_state["what_if_tenure"])

    st.markdown(
        f'<div class="context-strip">'
        f'<span>Account <span class="mono-chip">{active_id}</span></span>'
        f'<span>{DATASET_LABELS[dataset_name]}</span>'
        f'<span>{mode_label}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1.05, 1.55, 1.05], gap="medium")

    with c1:
        prob = float(display_rec["churn_probability"])
        months = float(display_rec["estimated_remaining_months"])
        bill = float(display_rec["monthly_billing"])
        cv = float(display_rec["customer_value"])
        total_span = max(completed_months + months, 1.0)
        past_pct = round(100.0 * completed_months / total_span, 1)
        rem_pct = round(100.0 - past_pct, 1)
        st.markdown(
            f"""
            <div class="triad-card">
              <div>
                <div class="triad-label">{SVG_ACTIVITY}<span>Churn risk and timing</span></div>
                <div class="triad-figure-row">
                  <span class="triad-figure">{prob*100:.1f}%</span>
                  {_risk_tag(prob)}
                </div>
                <div class="horizon-wrap">
                  <div class="horizon-meta">
                    <span>Tenure {completed_months:.0f} mo</span>
                    <span>Est. remaining {months:.1f} mo</span>
                  </div>
                  <div class="horizon-track">
                    <div class="horizon-past" style="width:{past_pct}%;"></div>
                    <div class="horizon-rem" style="width:{rem_pct}%;"></div>
                  </div>
                </div>
              </div>
              <div class="card-kv">
                Monthly bill <strong>{_fmt_gbp(bill)}</strong> &nbsp;·&nbsp; Est. value <strong>{_fmt_gbp(cv)}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        reasons_list = display_rec.get("top_reasons", [])
        st.markdown(
            f"""
            <div class="triad-card">
              <div>
                <div class="triad-label">{SVG_TEXT}<span>Key account signals</span></div>
                <div class="nlg-prose">{display_rec['explanation_text']}</div>
              </div>
              <div>{_format_driver_rows(reasons_list)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        saving = float(display_rec["expected_saving"])
        offer = str(display_rec["offer_level"])
        urgency = str(display_rec["urgency_tier"])
        st.markdown(
            f"""
            <div class="triad-card">
              <div>
                <div class="triad-label">{SVG_TAG}<span>Recommended action</span></div>
                <div class="triad-figure-row">
                  <span class="triad-figure">{_fmt_gbp(saving)}</span>
                  {_offer_tag(offer)}
                </div>
                <div style="font-size:13px; color:var(--text-secondary);">
                  Priority: <strong style="color:var(--text-primary); font-weight:500;">{urgency}</strong>
                </div>
              </div>
              <div class="card-kv">
                Assumes £{DEFAULT_CONTACT_COST:.0f} contact, £{DEFAULT_OFFER_COST:.0f} offer, {int(DEFAULT_OFFER_SUCCESS_RATE*100)}% acceptance
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="caveat-line">'
        "Statistical model estimates represent learned associations rather than causal claims. "
        "Expected savings reflect simulated retention economics under baseline cost assumptions."
        "</div>",
        unsafe_allow_html=True,
    )

    tab_whatif, tab_profile, tab_xai = st.tabs([
        "What-if simulator",
        "Account profile",
        "Feature attribution table",
    ])

    with tab_whatif:
        edited = raw_row_df.copy()
        if dataset_name == DATASET_IBM:
            w1, w2, w3, w4 = st.columns(4, gap="medium")
            with w1:
                new_tenure = st.slider("Tenure (months)", 0, 72, int(edited["tenure"].iloc[0]), key=f"wi_ten_{active_id}")
                new_monthly = st.number_input("Monthly bill (£)", min_value=0.0, max_value=300.0, value=float(edited["MonthlyCharges"].iloc[0]), step=1.0, key=f"wi_mc_{active_id}")
            with w2:
                contract_opts = ["Month-to-month", "One year", "Two year"]
                cur_c = str(edited["Contract"].iloc[0])
                new_contract = st.selectbox("Plan type", contract_opts, index=contract_opts.index(cur_c) if cur_c in contract_opts else 0, key=f"wi_con_{active_id}")
                inet_opts = ["DSL", "Fiber optic", "No"]
                cur_i = str(edited["InternetService"].iloc[0])
                new_inet = st.selectbox("Internet service", inet_opts, index=inet_opts.index(cur_i) if cur_i in inet_opts else 0, key=f"wi_net_{active_id}")
            with w3:
                pay_opts = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
                cur_p = str(edited["PaymentMethod"].iloc[0])
                new_pay = st.selectbox("Payment method", pay_opts, index=pay_opts.index(cur_p) if cur_p in pay_opts else 0, key=f"wi_pay_{active_id}")
                sec_opts = ["No", "Yes", "No internet service"]
                cur_s = str(edited["OnlineSecurity"].iloc[0])
                new_sec = st.selectbox("Online security", sec_opts, index=sec_opts.index(cur_s) if cur_s in sec_opts else 0, key=f"wi_sec_{active_id}")
            with w4:
                tech_opts = ["No", "Yes", "No internet service"]
                cur_t = str(edited["TechSupport"].iloc[0])
                new_tech = st.selectbox("Tech support", tech_opts, index=tech_opts.index(cur_t) if cur_t in tech_opts else 0, key=f"wi_tech_{active_id}")
                paper_opts = ["Yes", "No"]
                cur_pp = str(edited["PaperlessBilling"].iloc[0])
                new_paper = st.selectbox("Paperless billing", paper_opts, index=paper_opts.index(cur_pp) if cur_pp in paper_opts else 0, key=f"wi_pp_{active_id}")

            edited["tenure"] = new_tenure
            edited["MonthlyCharges"] = new_monthly
            edited["TotalCharges"] = max(float(new_tenure) * float(new_monthly), 0.0)
            edited["Contract"] = new_contract
            edited["InternetService"] = new_inet
            edited["PaymentMethod"] = new_pay
            edited["OnlineSecurity"] = new_sec
            edited["TechSupport"] = new_tech
            edited["PaperlessBilling"] = new_paper
            edited["charge_per_tenure_month"] = new_monthly
            new_bill = float(new_monthly)
            edited_tenure = float(new_tenure)
        else:
            w1, w2, w3, w4 = st.columns(4, gap="medium")
            with w1:
                cur_m = int(pd.to_numeric(edited["MonthsInService"].iloc[0], errors="coerce") or 12)
                new_m = st.slider("Tenure (months)", 1, 72, max(1, min(72, cur_m)), key=f"wi_c2c_m_{active_id}")
                cur_rev = float(pd.to_numeric(edited["MonthlyRevenue"].iloc[0], errors="coerce") or 50.0)
                new_rev = st.number_input("Monthly revenue (£)", min_value=0.0, max_value=1500.0, value=max(0.0, cur_rev), step=2.0, key=f"wi_c2c_rev_{active_id}")
            with w2:
                cur_min = float(pd.to_numeric(edited["MonthlyMinutes"].iloc[0], errors="coerce") or 300.0)
                new_min = st.number_input("Monthly minutes", min_value=0.0, max_value=10000.0, value=max(0.0, cur_min), step=25.0, key=f"wi_c2c_min_{active_id}")
                cur_care = float(pd.to_numeric(edited["CustomerCareCalls"].iloc[0], errors="coerce") or 0.0)
                new_care = st.number_input("Support calls", min_value=0.0, max_value=100.0, value=max(0.0, cur_care), step=1.0, key=f"wi_c2c_care_{active_id}")
            with w3:
                cur_drop = float(pd.to_numeric(edited["DroppedCalls"].iloc[0], errors="coerce") or 0.0)
                new_drop = st.number_input("Dropped calls", min_value=0.0, max_value=200.0, value=max(0.0, cur_drop), step=1.0, key=f"wi_c2c_drop_{active_id}")
                cur_eq = int(pd.to_numeric(edited["CurrentEquipmentDays"].iloc[0], errors="coerce") or 300)
                new_eq = st.slider("Handset age (days)", 0, 2000, max(0, min(2000, cur_eq)), key=f"wi_c2c_eq_{active_id}")
            with w4:
                cr_opts = ["1-Highest", "2-High", "3-Good", "4-Medium", "5-Low", "6-VeryLow", "7-Lowest"]
                cur_cr = str(edited["CreditRating"].iloc[0])
                new_cr = st.selectbox("Credit tier", cr_opts, index=cr_opts.index(cur_cr) if cur_cr in cr_opts else 3, key=f"wi_c2c_cr_{active_id}")

            edited["MonthsInService"] = new_m
            edited["MonthlyRevenue"] = new_rev
            edited["MonthlyMinutes"] = new_min
            edited["CustomerCareCalls"] = new_care
            edited["DroppedCalls"] = new_drop
            edited["CurrentEquipmentDays"] = new_eq
            edited["CreditRating"] = new_cr
            new_bill = float(new_rev)
            edited_tenure = float(new_m)

        b_apply, b_reset, _ = st.columns([0.9, 0.85, 4.25], gap="small")
        with b_apply:
            if st.button("Recalculate offer", type="primary", key=f"btn_wi_{active_id}"):
                from src.common.inference import score_single_customer_what_if

                srv = get_serving_bundle(dataset_name)
                sim = score_single_customer_what_if(
                    edited_raw_row=edited,
                    bundle=srv["bundle"],
                    cph=srv["cph"],
                    cox_covariate_cols=srv["cox_covariate_cols"],
                    cox_train_stats=srv["cox_train_stats"],
                    duration_col=srv["duration_col"],
                    monthly_bill=new_bill,
                    shap_explainer=srv["shap_explainer"],
                    assumptions=CostAssumptions(),
                    premium_cutoff=srv["premium_cutoff"],
                )
                st.session_state[what_if_key] = sim
                st.session_state["what_if_tenure"] = edited_tenure
                st.rerun()
        with b_reset:
            if st.button("Reset record", key=f"btn_reset_{active_id}"):
                st.session_state.pop(what_if_key, None)
                st.session_state.pop("what_if_tenure", None)
                st.rerun()

    with tab_profile:
        prof_row = raw_row_df.drop(columns=["actual_churn"], errors="ignore").T.rename(columns={raw_row_df.index[0]: "Value"})
        prof_row["Value"] = prof_row["Value"].astype(str)
        st.dataframe(prof_row, width="stretch", height=280)

    with tab_xai:
        reasons_df = pd.DataFrame(display_rec.get("top_reasons", []))
        if not reasons_df.empty:
            if "raw_value" in reasons_df.columns:
                reasons_df["raw_value"] = reasons_df["raw_value"].astype(str)
            st.dataframe(reasons_df, width="stretch")
        else:
            st.info("No individual feature breakdown available.")


def _build_savings_curve_chart(
    live_df: pd.DataFrame,
    comp: dict,
    dataset_name: str,
) -> go.Figure:
    sorted_df = live_df.sort_values("expected_saving", ascending=False).reset_index(drop=True)
    cum_saving = sorted_df["expected_saving"].cumsum().to_numpy()
    fractions = (np.arange(1, len(sorted_df) + 1) / len(sorted_df)) * 100.0

    if len(fractions) > 400:
        idx = np.linspace(0, len(fractions) - 1, 400, dtype=int)
        fractions = fractions[idx]
        cum_saving = cum_saving[idx]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fractions,
            y=cum_saving,
            mode="lines",
            name="Cost-aware ranking",
            line={"color": "#0b5cad", "width": 2.5},
            hovertemplate="Contacted: %{x:.1f}%<br>Projected saving: £%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=comp["naive_projected_saving"],
        line_dash="dash",
        line_color="#6b7487",
        line_width=1.5,
        annotation_text=f"Naive p >= 0.5 baseline (£{comp['naive_projected_saving']:,.0f})",
        annotation_position="bottom right",
        annotation_font={"size": 12, "color": "#4b5565"},
    )
    fig.add_trace(
        go.Scatter(
            x=[comp["cost_aware_contact_rate_pct"]],
            y=[comp["cost_aware_projected_saving"]],
            mode="markers",
            name="Recommended cutoff",
            marker={"color": "#15803d", "size": 9},
            hovertemplate="Cutoff: %{x:.1f}%<br>Net saving: £%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={
            "text": f"Projected retention savings by contact share ({DATASET_LABELS[dataset_name]})",
            "font": {"size": 15, "color": "#111827", "family": "IBM Plex Sans"},
            "x": 0.0,
        },
        height=336,
        margin={"l": 12, "r": 16, "t": 44, "b": 36},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "IBM Plex Sans", "size": 12, "color": "#4b5565"},
        xaxis={
            "title": "Share of held-out customers contacted (%)",
            "gridcolor": "rgba(17,24,39,0.06)",
            "zeroline": False,
        },
        yaxis={
            "title": "Cumulative projected net saving (£)",
            "gridcolor": "rgba(17,24,39,0.06)",
            "zerolinecolor": "rgba(17,24,39,0.12)",
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
    )
    return fig


def render_performance_screen() -> None:
    summary = get_summary_metrics()

    c_ds, c_s1, c_s2, c_s3, c_s4 = st.columns([1.4, 1.0, 1.0, 1.0, 1.0], gap="medium")
    with c_ds:
        dataset_name = st.selectbox(
            "Held-out cohort (20% split, seed 42)",
            options=[DATASET_IBM, DATASET_CELL2CELL],
            format_func=lambda k: DATASET_LABELS[k],
            key="perf_dataset",
        )
    with c_s1:
        contact_cost = st.slider("Contact cost (£)", 1.0, 20.0, DEFAULT_CONTACT_COST, 0.5, key="cfg_cc")
    with c_s2:
        offer_cost = st.slider("Offer cost (£)", 5.0, 50.0, DEFAULT_OFFER_COST, 1.0, key="cfg_oc")
    with c_s3:
        success_rate = st.slider("Success rate", 0.05, 0.60, DEFAULT_OFFER_SUCCESS_RATE, 0.05, key="cfg_sr")
    with c_s4:
        negligible_buf = st.slider("Min saving (£)", 0.0, 15.0, DEFAULT_NEGLIGIBLE_SAVING, 1.0, key="cfg_min")

    unified_df = get_unified_table(dataset_name)
    ds_info = summary["within_dataset"][dataset_name]
    xai_info = ds_info["xai_summary"]
    cox_info = ds_info["cox_diagnostics"]

    assump = CostAssumptions(
        contact_cost=contact_cost,
        offer_cost=offer_cost,
        offer_success_rate=success_rate,
        negligible_saving_threshold=negligible_buf,
        premium_quantile=DEFAULT_PREMIUM_QUANTILE,
    )
    live_df, _ = recommend_dataframe(unified_df, assumptions=assump)
    comp = evaluate_against_naive_baseline(live_df, assumptions=assump, naive_threshold=DEFAULT_NAIVE_THRESHOLD)

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">Projected saving (cost-aware)</div>
              <div class="stat-value">£{comp['cost_aware_projected_saving']:,.0f}</div>
              <div class="stat-delta pos">+£{comp['incremental_saving_vs_naive']:,.0f} vs naive p >= 0.5</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">Recommended contacts</div>
              <div class="stat-value">{comp['cost_aware_contacts']:,}</div>
              <div class="stat-delta">{comp['cost_aware_contact_rate_pct']}% of {comp['n_customers']:,} customers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">Naive baseline saving (p >= 0.5)</div>
              <div class="stat-value">£{comp['naive_projected_saving']:,.0f}</div>
              <div class="stat-delta">{comp['naive_contacts']:,} contacts ({comp['naive_contact_rate_pct']}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="stat-card">
              <div class="stat-label">Explanation readability</div>
              <div class="stat-value">{xai_info['mean_flesch_reading_ease']:.1f}</div>
              <div class="stat-delta accent">Flesch Reading Ease · {xai_info['mean_top3_direction_agreement_pct']:.1f}% SHAP/LIME match</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    c_chart, c_tier = st.columns([2.1, 1.0], gap="medium")
    with c_chart:
        fig = _build_savings_curve_chart(live_df, comp, dataset_name)
        st.plotly_chart(fig, width="stretch")

    with c_tier:
        tier_summary = (
            live_df.groupby("offer_level", as_index=False)
            .agg(
                Customers=("customer_id", "count"),
                Avg_Saving=("expected_saving", "mean"),
                Total_Saving=("expected_saving", "sum"),
            )
            .sort_values("Total_Saving", ascending=False)
        )
        tier_summary["Share"] = (100.0 * tier_summary["Customers"] / len(live_df)).round(1).astype(str) + "%"
        tier_summary["Avg saving"] = tier_summary["Avg_Saving"].map(lambda v: _fmt_gbp(float(v), 2))
        tier_summary["Total saving"] = tier_summary["Total_Saving"].map(lambda v: _fmt_gbp(float(v), 0))
        st.markdown("**Offer tier allocation**")
        st.dataframe(
            tier_summary[["offer_level", "Customers", "Share", "Avg saving", "Total saving"]].rename(
                columns={"offer_level": "Tier"}
            ),
            width="stretch",
            hide_index=True,
            height=143,
        )
        st.caption(
            f"Cell2Cell historical retention acceptance: {summary['cell2cell_empirical_retention']['offer_acceptance_rate_per_called_customer_pct']}% among retention calls"
        )

    tab_cases, tab_models, tab_surv_xai, tab_cross = st.tabs([
        "Representative customer cases",
        "Predictive models and calibration",
        "Survival analysis, SHAP and sensitivity",
        "Cross-dataset transfer",
    ])

    with tab_cases:
        reps = []
        for lvl in ["Premium Offer", "Light Offer", "No Contact"]:
            sub = live_df[live_df["offer_level"] == lvl].sort_values("expected_saving", ascending=(lvl == "No Contact"))
            reps.append(sub.head(4))
        rep_df = pd.concat(reps)[[
            "customer_id", "churn_probability", "estimated_remaining_months",
            "monthly_billing", "expected_saving", "offer_level", "urgency_tier", "explanation_text"
        ]]
        st.dataframe(rep_df, width="stretch", hide_index=True, height=320)

    with tab_models:
        bench_df = get_benchmarks(dataset_name)
        st.markdown(f"Selected downstream classifier: `{ds_info['selected_model']}` (imbalance: `{ds_info['imbalance_strategy']}`, calibration: `{ds_info['calibration_method']}`)")
        st.dataframe(bench_df, width="stretch", hide_index=True)

        p1, p2 = st.columns(2, gap="medium")
        pr_img = figure_path(f"{dataset_name}_pr_curves.png")
        cal_img = figure_path(f"{dataset_name}_calibration_curves.png")
        if pr_img:
            p1.image(str(pr_img), caption="Precision-Recall curves on held-out cohort")
        if cal_img:
            p2.image(str(cal_img), caption="Post-hoc probability calibration reliability")

    with tab_surv_xai:
        st.markdown(
            f"Cox PH Concordance: train `{cox_info['train_c_index']}`, held-out test `{cox_info['test_c_index']}` · "
            f"PH check: {cox_info['ph_check_summary']}"
        )
        st.markdown(
            f"Explainability: sign faithfulness `{xai_info['sign_faithfulness_rate_pct']}%`, "
            f"mean Flesch Reading Ease `{xai_info['mean_flesch_reading_ease']}` ({xai_info['pct_above_target_60']}% above 60), "
            f"SHAP-LIME top-3 directional agreement `{xai_info['mean_top3_direction_agreement_pct']}%`"
        )
        g1, g2 = st.columns(2, gap="medium")
        shap_img = figure_path(f"{dataset_name}_global_shap.png")
        sens_img = figure_path(f"{dataset_name}_sensitivity_heatmap.png")
        if shap_img:
            g1.image(str(shap_img), caption="Global recombined SHAP feature importance")
        if sens_img:
            g2.image(str(sens_img), caption="Financial sensitivity across offer cost and response rate")

        km_file = f"{dataset_name}_km_Contract.png" if dataset_name == DATASET_IBM else f"{dataset_name}_km_CreditRating.png"
        km_img = figure_path(km_file)
        if km_img:
            st.image(str(km_img), caption="Stratified Kaplan-Meier survival curve", width=680)

    with tab_cross:
        cross_df = get_cross_benchmarks()
        st.dataframe(cross_df, width="stretch", hide_index=True)
        st.info(
            "Cell2Cell lacks contract type, payment method, internet service, and add-on services. "
            "Cross-dataset transfer runs strictly on the 6 aligned shared features, documenting domain compatibility limits."
        )


def main() -> None:
    st.markdown(
        """
        <div class="wb-header">
          <h1 class="wb-title">Telecom Churn Retention Workbench</h1>
          <div class="wb-meta"><span class="wb-dot"></span><span>20% held-out cohorts · Seed 42</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    screen = st.radio(
        "Navigation",
        options=["Customer Lookup", "Performance Overview"],
        horizontal=True,
        label_visibility="collapsed",
        key="nav_screen",
    )
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if screen == "Customer Lookup":
        render_customer_lookup_screen()
    else:
        render_performance_screen()


if __name__ == "__main__":
    main()
