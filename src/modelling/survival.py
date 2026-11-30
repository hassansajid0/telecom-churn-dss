from __future__ import annotations

import io
import contextlib
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index


def fit_kaplan_meier_groups(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    group_col: str,
    max_groups: int = 5,
) -> dict[str, dict[str, list[float]]]:
    curves: dict[str, dict[str, list[float]]] = {}
    top_levels = df[group_col].astype(str).value_counts().head(max_groups).index.tolist()
    for level in top_levels:
        sub = df[df[group_col].astype(str) == level]
        if len(sub) < 10:
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=np.maximum(sub[duration_col].to_numpy(dtype=float), 0.5),
            event_observed=sub[event_col].to_numpy(dtype=int),
            label=str(level),
        )
        sf = kmf.survival_function_
        curves[str(level)] = {
            "timeline": [round(float(t), 2) for t in sf.index.to_numpy()],
            "survival_prob": [round(float(v), 4) for v in sf.iloc[:, 0].to_numpy()],
            "n_customers": int(len(sub)),
            "events": int(sub[event_col].sum()),
            "median_survival": None if np.isinf(kmf.median_survival_time_) else round(float(kmf.median_survival_time_), 2),
        }
    return curves


def prepare_cox_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    covariate_cols: list[str],
    max_ohe_levels: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    X_tr = train_df[covariate_cols].copy()
    X_te = test_df[covariate_cols].copy()

    num_cols = X_tr.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in covariate_cols if c not in num_cols]

    kept_cats = [c for c in cat_cols if X_tr[c].nunique(dropna=True) <= max_ohe_levels]

    parts_tr: list[pd.DataFrame] = []
    parts_te: list[pd.DataFrame] = []

    if num_cols:
        tr_num = X_tr[num_cols].astype(float)
        te_num = X_te[num_cols].astype(float)
        medians = tr_num.median().fillna(0.0)
        tr_num = tr_num.fillna(medians)
        te_num = te_num.fillna(medians)
        means = tr_num.mean()
        stds = tr_num.std(ddof=0).replace(0.0, 1.0)
        parts_tr.append((tr_num - means) / stds)
        parts_te.append((te_num - means) / stds)

    for col in kept_cats:
        levels = sorted(X_tr[col].astype(str).unique().tolist())
        if len(levels) <= 1:
            continue
        for lvl in levels[1:]:
            col_name = f"{col}__{lvl}"
            parts_tr.append(pd.DataFrame({col_name: (X_tr[col].astype(str) == lvl).astype(float)}, index=X_tr.index))
            parts_te.append(pd.DataFrame({col_name: (X_te[col].astype(str) == lvl).astype(float)}, index=X_te.index))

    cov_tr = pd.concat(parts_tr, axis=1)
    cov_te = pd.concat(parts_te, axis=1)

    keep_cols = [c for c in cov_tr.columns if cov_tr[c].std(ddof=0) > 1e-4]
    cov_tr = cov_tr[keep_cols]
    cov_te = cov_te[keep_cols]

    cox_tr = cov_tr.copy()
    cox_tr[duration_col] = np.maximum(train_df[duration_col].to_numpy(dtype=float), 0.5)
    cox_tr[event_col] = train_df[event_col].to_numpy(dtype=int)

    cox_te = cov_te.copy()
    cox_te[duration_col] = np.maximum(test_df[duration_col].to_numpy(dtype=float), 0.5)
    cox_te[event_col] = test_df[event_col].to_numpy(dtype=int)

    return cox_tr, cox_te, keep_cols


def fit_cox_model(
    cox_train_df: pd.DataFrame,
    cox_test_df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    penalizer: float = 0.05,
) -> tuple[CoxPHFitter, dict[str, Any]]:
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(cox_train_df, duration_col=duration_col, event_col=event_col)

    train_c_index = float(cph.concordance_index_)
    test_partial_hazards = cph.predict_partial_hazard(cox_test_df)
    test_c_index = float(
        concordance_index(
            cox_test_df[duration_col],
            -test_partial_hazards,
            cox_test_df[event_col],
        )
    )

    ph_summary_text = ""
    ph_n_violations = 0
    ph_total = 0
    try:
        ph_res = proportional_hazard_test(cph, cox_train_df, time_transform="rank")
        ph_df = ph_res.summary
        ph_total = int(len(ph_df))
        ph_n_violations = int((ph_df["p"] < 0.05).sum())
        ph_summary_text = (
            f"{ph_total - ph_n_violations}/{ph_total} covariates satisfy PH (p >= 0.05); "
            f"{ph_n_violations} show time-dependent departure (penalizer={penalizer} applied)."
        )
    except Exception as exc:
        ph_summary_text = f"PH diagnostic fallback note: {exc}"

    top_hazards = (
        cph.summary[["coef", "exp(coef)", "p"]]
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .head(10)
        .drop(columns=["abs_coef"])
        .round(4)
        .to_dict(orient="index")
    )

    diagnostics = {
        "duration_col": duration_col,
        "covariates_count": int(cox_train_df.shape[1] - 2),
        "train_c_index": round(train_c_index, 4),
        "test_c_index": round(test_c_index, 4),
        "ph_covariates_tested": ph_total,
        "ph_violations_p_lt_0_05": ph_n_violations,
        "ph_check_summary": ph_summary_text,
        "top_hazard_ratios": top_hazards,
        "max_observed_duration": float(cox_train_df[duration_col].max()),
    }
    return cph, diagnostics


def predict_conditional_remaining_months(
    cph: CoxPHFitter,
    covariate_df: pd.DataFrame,
    current_tenure_months: np.ndarray | pd.Series,
    max_horizon_months: float | None = None,
) -> np.ndarray:
    t0_arr = np.maximum(np.asarray(current_tenure_months, dtype=float), 0.0)
    t_max = float(max_horizon_months or float(cph.durations.max()))
    time_grid = np.linspace(0.0, t_max, num=int(max(t_max, 24)) + 1)

    sf = cph.predict_survival_function(covariate_df, times=time_grid)
    sf_vals = sf.to_numpy(dtype=float)

    remaining = np.zeros(len(t0_arr), dtype=float)
    for idx, t0 in enumerate(t0_arr):
        s_curve = sf_vals[:, idx]
        t0_clamped = min(t0, t_max * 0.98)
        s_t0 = float(np.interp(t0_clamped, time_grid, s_curve))
        s_t0 = max(s_t0, 0.05)

        future_mask = time_grid >= t0_clamped
        u_grid = np.concatenate(([t0_clamped], time_grid[future_mask]))
        s_future = np.concatenate(([s_t0], s_curve[future_mask]))
        cond_surv = np.clip(s_future / s_t0, 0.0, 1.0)

        rmrl = float(np.trapezoid(cond_surv, u_grid) if hasattr(np, "trapezoid") else np.trapz(cond_surv, u_grid))
        remaining[idx] = max(round(rmrl, 2), 0.5)

    return remaining
