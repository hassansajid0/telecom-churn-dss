from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.common.config import FIGURES_DIR


def save_pr_and_calibration_plots(
    dataset_name: str,
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    calibration_bins_by_model: dict[str, dict[str, list[float]]],
) -> tuple[Path, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=180)
    baseline_rate = float(np.mean(y_true))
    ax.axhline(baseline_rate, linestyle="--", color="gray", label=f"No-skill baseline ({baseline_rate:.2f})")
    for label, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, linewidth=2, label=f"{label} (PR-AUC={ap:.3f})")
    ax.set_xlabel("Recall (Churn Class)")
    ax.set_ylabel("Precision (Churn Class)")
    ax.set_title(f"Precision-Recall Curves — {dataset_name}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    pr_path = FIGURES_DIR / f"{dataset_name}_pr_curves.png"
    fig.tight_layout()
    fig.savefig(pr_path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=180)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, bins in calibration_bins_by_model.items():
        ax.plot(
            bins["mean_predicted_prob"],
            bins["fraction_of_positives"],
            marker="o",
            linewidth=2,
            label=label,
        )
    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title(f"Probability Calibration Curves — {dataset_name}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    cal_path = FIGURES_DIR / f"{dataset_name}_calibration_curves.png"
    fig.tight_layout()
    fig.savefig(cal_path)
    plt.close(fig)

    return pr_path, cal_path


def save_kaplan_meier_plot(
    dataset_name: str,
    group_col: str,
    km_curves: dict[str, dict[str, list[float]]],
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=180)
    for level, data in km_curves.items():
        ax.step(
            data["timeline"],
            data["survival_prob"],
            where="post",
            linewidth=2,
            label=f"{level} (n={data['n_customers']})",
        )
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Retention Probability S(t)")
    ax.set_title(f"Kaplan-Meier Survival by {group_col} — {dataset_name}")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    out_path = FIGURES_DIR / f"{dataset_name}_km_{group_col}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_global_shap_plot(
    dataset_name: str,
    shap_matrix: np.ndarray,
    encoded_feature_names: list[str],
    encoded_to_parent: dict[str, str],
    top_n: int = 12,
) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    parent_abs: dict[str, np.ndarray] = {}
    for idx, enc in enumerate(encoded_feature_names):
        parent = encoded_to_parent.get(enc, enc)
        if parent not in parent_abs:
            parent_abs[parent] = np.zeros(shap_matrix.shape[0], dtype=float)
        parent_abs[parent] += shap_matrix[:, idx]

    mean_abs = {p: float(np.mean(np.abs(vals))) for p, vals in parent_abs.items()}
    top_items = sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True)[:top_n][::-1]

    labels = [k for k, _ in top_items]
    values = [v for _, v in top_items]

    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=180)
    ax.barh(labels, values, color="#1f6feb")
    ax.set_xlabel("Mean |SHAP Contribution| (Parent-Level Recombined)")
    ax.set_title(f"Global Feature Importance (SHAP) — {dataset_name}")
    ax.grid(axis="x", alpha=0.25)
    out_path = FIGURES_DIR / f"{dataset_name}_global_shap.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_profit_and_sensitivity_plots(
    dataset_name: str,
    ranked_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    baseline_comparison: dict[str, Any],
) -> tuple[Path, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sorted_df = ranked_df.sort_values("expected_saving", ascending=False).reset_index(drop=True)
    cum_saving = sorted_df["expected_saving"].cumsum().to_numpy()
    fractions = (np.arange(1, len(sorted_df) + 1) / len(sorted_df)) * 100.0

    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=180)
    ax.plot(fractions, cum_saving, linewidth=2.2, color="#1f6feb", label="Cost-aware ranking")
    ax.axhline(
        baseline_comparison["naive_projected_saving"],
        color="#d97706",
        linestyle="--",
        linewidth=1.8,
        label=f"Naive p>=0.5 baseline (£{baseline_comparison['naive_projected_saving']:,.0f})",
    )
    opt_pct = baseline_comparison["cost_aware_contact_rate_pct"]
    opt_val = baseline_comparison["cost_aware_projected_saving"]
    ax.scatter([opt_pct], [opt_val], color="#16a34a", zorder=5, s=60, label=f"Targeted cutoff ({opt_pct:.1f}% -> £{opt_val:,.0f})")
    ax.set_xlabel("Percentage of Customers Contacted (%)")
    ax.set_ylabel("Cumulative Projected Net Saving (£)")
    ax.set_title(f"Projected Retention Savings Curve — {dataset_name}")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    profit_path = FIGURES_DIR / f"{dataset_name}_profit_curve.png"
    fig.tight_layout()
    fig.savefig(profit_path)
    plt.close(fig)

    sub = sensitivity_df[sensitivity_df["contact_cost"] == 5.0]
    if sub.empty:
        sub = sensitivity_df
    piv = sub.pivot_table(
        index="offer_cost",
        columns="offer_success_rate",
        values="cost_aware_projected_saving",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    im = ax.imshow(piv.to_numpy(), cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{int(c*100)}%" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"£{r:.0f}" for r in piv.index])
    ax.set_xlabel("Assumed Offer Success Rate")
    ax.set_ylabel("Assumed Offer Cost")
    ax.set_title(f"Sensitivity of Projected Savings (£, Contact=£5) — {dataset_name}")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"£{piv.iloc[i, j]:,.0f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Projected Saving (£)")
    sens_path = FIGURES_DIR / f"{dataset_name}_sensitivity_heatmap.png"
    fig.tight_layout()
    fig.savefig(sens_path)
    plt.close(fig)

    return profit_path, sens_path
