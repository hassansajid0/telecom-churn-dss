from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.common.config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    DATASET_CELL2CELL,
    DATASET_IBM,
    DATASET_LABELS,
    METRICS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
)
from src.common.io_utils import read_json, write_json
from src.common.plots import (
    save_global_shap_plot,
    save_kaplan_meier_plot,
    save_pr_and_calibration_plots,
    save_profit_and_sensitivity_plots,
)
from src.common.schema import validate_unified_records
from src.pipeline.generate_docs import generate_evaluation_summary_md
from src.data_pipeline.acquire import acquire_datasets
from src.data_pipeline.prepare import (
    build_encoded_to_parent_map,
    make_preprocessor,
    run_data_pipeline,
)
from src.data_pipeline.profile import run_profiling
from src.explanations.explainer import (
    aggregate_encoded_contributions,
    build_shap_explainer,
    compute_shap_matrix,
    explain_cohort,
)
from src.explanations.nlg import generate_plain_explanation, score_flesch_reading_ease
from src.modelling.classifiers import run_benchmark_and_select
from src.modelling.metrics_and_cards import evaluate_binary_predictions, write_model_card
from src.modelling.survival import (
    fit_cox_model,
    fit_kaplan_meier_groups,
    predict_conditional_remaining_months,
    prepare_cox_matrix,
)
from src.recommendations.engine import (
    CostAssumptions,
    evaluate_against_naive_baseline,
    recommend_dataframe,
    run_sensitivity_analysis,
)


def _save_bundle_for_serving(bundle: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def _run_within_dataset_track(
    dataset_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    duration_col: str,
    cox_excluded_cols: list[str],
    km_group_cols: list[str],
) -> dict[str, Any]:
    print(f"\n=== Running within-dataset track: {dataset_name} ===")
    y_train = train_df["actual_churn"].to_numpy(dtype=int)
    y_test = test_df["actual_churn"].to_numpy(dtype=int)
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    def prep_factory() -> Any:
        return make_preprocessor(num_cols=num_cols, cat_cols=cat_cols, rare_min_freq=0.015)

    bench_df, bundles, best_bundle, exp_logs = run_benchmark_and_select(
        dataset_name=dataset_name,
        track_name="within_dataset_native",
        preprocessor_factory=prep_factory,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        encoded_to_parent_builder=build_encoded_to_parent_map,
        include_decision_tree_baseline=True,
    )

    model_probs: dict[str, np.ndarray] = {}
    cal_bins: dict[str, dict[str, list[float]]] = {}
    for m_name, b in bundles.items():
        p = b.predict_calibrated_proba(X_test)
        m_eval = evaluate_binary_predictions(y_test, p)
        label = f"{m_name} ({b.imbalance_strategy}, {b.calibration_method})"
        model_probs[label] = p
        cal_bins[label] = m_eval["calibration_bins"]
    save_pr_and_calibration_plots(dataset_name, y_test, model_probs, cal_bins)

    km_all: dict[str, Any] = {}
    for gcol in km_group_cols:
        km_curves = fit_kaplan_meier_groups(train_df, duration_col=duration_col, event_col="actual_churn", group_col=gcol)
        km_all[gcol] = km_curves
        save_kaplan_meier_plot(dataset_name, gcol, km_curves)

    cox_covs = [c for c in feature_cols if c not in set(cox_excluded_cols)]
    cox_tr, cox_te, kept_cox_cols = prepare_cox_matrix(
        train_df, test_df, duration_col=duration_col, event_col="actual_churn", covariate_cols=cox_covs
    )
    cph, cox_diag = fit_cox_model(cox_tr, cox_te, duration_col=duration_col, event_col="actual_churn", penalizer=0.08)

    cox_num_cols = [c for c in cox_covs if pd.api.types.is_numeric_dtype(train_df[c])]
    cox_cat_cols = [c for c in cox_covs if c not in cox_num_cols]
    tr_num_filled = train_df[cox_num_cols].astype(float)
    tr_medians = tr_num_filled.median().fillna(0.0)
    tr_num_filled = tr_num_filled.fillna(tr_medians)
    cox_train_stats = {
        "num_medians": {c: float(tr_medians[c]) for c in cox_num_cols},
        "num_means": {c: float(tr_num_filled[c].mean()) for c in cox_num_cols},
        "num_stds": {c: float(tr_num_filled[c].std(ddof=0) or 1.0) for c in cox_num_cols},
        "cat_cols": cox_cat_cols,
    }

    rem_months_test = predict_conditional_remaining_months(
        cph,
        cox_te[kept_cox_cols],
        test_df[duration_col].to_numpy(dtype=float),
    )

    best_row = bench_df[bench_df["is_selected_downstream"] == True].iloc[0]
    cv_summary = {
        "pr_auc": best_row["cv_pr_auc"],
        "brier_score": best_row["cv_brier"],
        "roc_auc": "-",
        "f1_churn": "-",
        "precision_churn": "-",
        "recall_churn": "-",
        "accuracy_secondary": "-",
    }
    te_summary = {
        "pr_auc": best_row["test_pr_auc"],
        "brier_score": best_row["test_brier"],
        "roc_auc": best_row["test_roc_auc"],
        "f1_churn": best_row["test_f1_churn"],
        "precision_churn": best_row["test_precision_churn"],
        "recall_churn": best_row["test_recall_churn"],
        "accuracy_secondary": best_row["test_accuracy_secondary"],
    }
    write_model_card(
        filename=f"{dataset_name}_model_card.md",
        model_name=best_bundle.model_name,
        dataset_label=DATASET_LABELS[dataset_name],
        track_description="Within-Dataset Native Features",
        imbalance_strategy=best_bundle.imbalance_strategy,
        calibration_method=best_bundle.calibration_method,
        feature_count=len(best_bundle.encoded_to_parent),
        train_size=len(train_df),
        test_size=len(test_df),
        cv_metrics=cv_summary,
        test_metrics=te_summary,
        survival_summary=cox_diag,
    )

    cal_probs_test = best_bundle.predict_calibrated_proba(X_test)
    exp_df, xai_summary, shap_matrix, enc_names = explain_cohort(
        base_estimator=best_bundle.base_estimator,
        calibrated_predict_fn=best_bundle.predict_calibrated_proba_matrix_from_encoded,
        preprocessor=best_bundle.preprocessor,
        model_type=best_bundle.model_name,
        X_train_raw=X_train,
        X_eval_raw=X_test,
        probs_eval=cal_probs_test,
        encoded_to_parent=best_bundle.encoded_to_parent,
        lime_sample_size=100,
        random_seed=RANDOM_SEED,
    )
    save_global_shap_plot(dataset_name, shap_matrix, enc_names, best_bundle.encoded_to_parent)

    base_df = pd.DataFrame({
        "customer_id": test_df["customer_id"].astype(str).values,
        "dataset": dataset_name,
        "churn_probability": np.round(cal_probs_test, 4),
        "estimated_remaining_months": np.round(rem_months_test, 2),
        "monthly_billing": np.round(test_df["monthly_billing"].to_numpy(dtype=float), 2),
        "top_reasons_json": exp_df["top_reasons_json"].values,
        "explanation_text": exp_df["explanation_text"].values,
        "flesch_reading_ease": exp_df["flesch_reading_ease"].values,
        "sign_faithful": exp_df["sign_faithful"].values,
        "lime_top3_agreement_pct": exp_df["lime_top3_agreement_pct"].values,
        "actual_churn": y_test,
    })

    assumptions = CostAssumptions()
    unified_df, premium_cutoff = recommend_dataframe(base_df, assumptions=assumptions)
    validate_unified_records(unified_df)

    baseline_comp = evaluate_against_naive_baseline(unified_df, assumptions=assumptions)
    sens_df = run_sensitivity_analysis(unified_df)
    save_profit_and_sensitivity_plots(dataset_name, unified_df, sens_df, baseline_comp)

    unified_df.to_parquet(OUTPUTS_DIR / f"{dataset_name}_unified_test.parquet", index=False)
    sens_df.to_csv(METRICS_DIR / f"{dataset_name}_sensitivity.csv", index=False)
    bench_df.to_csv(METRICS_DIR / f"{dataset_name}_model_benchmarks.csv", index=False)

    X_tr_enc = best_bundle.preprocessor.transform(X_train)
    if hasattr(X_tr_enc, "toarray"):
        X_tr_enc = X_tr_enc.toarray()
    rng = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_tr_enc), size=min(150, len(X_tr_enc)), replace=False)
    shap_explainer = build_shap_explainer(best_bundle.base_estimator, X_tr_enc[bg_idx], best_bundle.model_name)

    _save_bundle_for_serving(
        {
            "bundle": best_bundle,
            "cph": cph,
            "cox_covariate_cols": kept_cox_cols,
            "cox_train_stats": cox_train_stats,
            "duration_col": duration_col,
            "shap_explainer": shap_explainer,
            "premium_cutoff": premium_cutoff,
        },
        MODELS_DIR / f"{dataset_name}_serving.joblib",
    )

    offer_counts = unified_df["offer_level"].value_counts().to_dict()
    urgency_counts = unified_df["urgency_tier"].value_counts().to_dict()

    return {
        "dataset": dataset_name,
        "selected_model": best_bundle.model_name,
        "imbalance_strategy": best_bundle.imbalance_strategy,
        "calibration_method": best_bundle.calibration_method,
        "benchmark_table": bench_df.to_dict(orient="records"),
        "experiment_logs": exp_logs,
        "cox_diagnostics": cox_diag,
        "kaplan_meier_groups": km_all,
        "xai_summary": xai_summary,
        "recommendation_baseline_comparison": baseline_comp,
        "premium_saving_cutoff": round(float(premium_cutoff), 2),
        "offer_distribution": offer_counts,
        "urgency_distribution": urgency_counts,
    }


def _run_cross_dataset_track(
    ibm_tr_sh: pd.DataFrame,
    ibm_te_sh: pd.DataFrame,
    c2c_tr_sh: pd.DataFrame,
    c2c_te_sh: pd.DataFrame,
    shared_num: list[str],
    shared_cat: list[str],
    shared_cols: list[str],
) -> dict[str, Any]:
    print("\n=== Running cross-dataset transfer track (shared features only) ===")

    def shared_prep_factory() -> Any:
        return make_preprocessor(num_cols=shared_num, cat_cols=shared_cat, rare_min_freq=None)

    results: list[dict[str, Any]] = []
    directions = [
        ("ibm_to_cell2cell", DATASET_IBM, ibm_tr_sh, ibm_te_sh, DATASET_CELL2CELL, c2c_te_sh),
        ("cell2cell_to_ibm", DATASET_CELL2CELL, c2c_tr_sh, c2c_te_sh, DATASET_IBM, ibm_te_sh),
    ]

    for dir_name, src_name, src_tr, src_te, tgt_name, tgt_te in directions:
        _, _, src_bundle, _ = run_benchmark_and_select(
            dataset_name=f"shared_{src_name}",
            track_name=dir_name,
            preprocessor_factory=shared_prep_factory,
            X_train=src_tr[shared_cols],
            y_train=src_tr["actual_churn"].to_numpy(dtype=int),
            X_test=src_te[shared_cols],
            y_test=src_te["actual_churn"].to_numpy(dtype=int),
            encoded_to_parent_builder=build_encoded_to_parent_map,
            include_decision_tree_baseline=False,
        )

        in_probs = src_bundle.predict_calibrated_proba(src_te[shared_cols])
        in_metrics = evaluate_binary_predictions(src_te["actual_churn"].to_numpy(dtype=int), in_probs)

        cross_probs = src_bundle.predict_calibrated_proba(tgt_te[shared_cols])
        cross_metrics = evaluate_binary_predictions(tgt_te["actual_churn"].to_numpy(dtype=int), cross_probs)

        X_src_enc = src_bundle.preprocessor.transform(src_tr[shared_cols])
        X_tgt_enc = src_bundle.preprocessor.transform(tgt_te[shared_cols].head(250))
        if hasattr(X_src_enc, "toarray"):
            X_src_enc = X_src_enc.toarray()
        if hasattr(X_tgt_enc, "toarray"):
            X_tgt_enc = X_tgt_enc.toarray()
        rng = np.random.default_rng(RANDOM_SEED)
        bg = X_src_enc[rng.choice(len(X_src_enc), size=min(150, len(X_src_enc)), replace=False)]
        explainer = build_shap_explainer(src_bundle.base_estimator, bg, src_bundle.model_name)
        smat = compute_shap_matrix(explainer, X_tgt_enc, src_bundle.model_name)
        enc_names = list(src_bundle.preprocessor.get_feature_names_out())
        cross_flesch = []
        for idx in range(min(250, len(tgt_te))):
            r = aggregate_encoded_contributions(
                smat[idx], enc_names, src_bundle.encoded_to_parent, tgt_te[shared_cols].iloc[idx]
            )[:3]
            txt = generate_plain_explanation(r, float(cross_probs[idx]), max_items=3)
            cross_flesch.append(score_flesch_reading_ease(txt))

        write_model_card(
            filename=f"cross_transfer_{dir_name}_model_card.md",
            model_name=src_bundle.model_name,
            dataset_label=f"{DATASET_LABELS[src_name]} -> {DATASET_LABELS[tgt_name]}",
            track_description=f"Cross-Dataset Transfer ({len(shared_cols)} Shared Features Only)",
            imbalance_strategy=src_bundle.imbalance_strategy,
            calibration_method=src_bundle.calibration_method,
            feature_count=len(src_bundle.encoded_to_parent),
            train_size=len(src_tr),
            test_size=len(tgt_te),
            cv_metrics=in_metrics,
            test_metrics=cross_metrics,
            limitations=[
                "Trained strictly on the 6 aligned shared features due to structural schema mismatch between IBM Telco and Cell2Cell.",
                "Demonstrates empirical domain-shift drop relative to within-dataset native models (Spec 1 & Spec 2).",
            ],
        )

        results.append({
            "direction": dir_name,
            "train_source": src_name,
            "test_target": tgt_name,
            "selected_model": src_bundle.model_name,
            "imbalance_strategy": src_bundle.imbalance_strategy,
            "calibration_method": src_bundle.calibration_method,
            "in_domain_shared_pr_auc": in_metrics["pr_auc"],
            "in_domain_shared_brier": in_metrics["brier_score"],
            "cross_dataset_pr_auc": cross_metrics["pr_auc"],
            "cross_dataset_brier": cross_metrics["brier_score"],
            "cross_dataset_roc_auc": cross_metrics["roc_auc"],
            "cross_dataset_f1_churn": cross_metrics["f1_churn"],
            "cross_dataset_accuracy_secondary": cross_metrics["accuracy_secondary"],
            "cross_explanation_mean_flesch": round(float(np.mean(cross_flesch)), 2),
        })

    pd.DataFrame(results).to_csv(METRICS_DIR / "cross_dataset_transfer.csv", index=False)
    return {"cross_dataset_results": results}


def run_all() -> dict[str, Any]:
    t0 = time.perf_counter()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    acquire_datasets()
    run_profiling()
    manifest = run_data_pipeline()

    ibm_tr = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_train_native.parquet")
    ibm_te = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_test_native.parquet")
    c2c_tr = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_train_native.parquet")
    c2c_te = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_test_native.parquet")

    ibm_tr_sh = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_train_shared.parquet")
    ibm_te_sh = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_test_shared.parquet")
    c2c_tr_sh = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_train_shared.parquet")
    c2c_te_sh = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_test_shared.parquet")

    ibm_summary = _run_within_dataset_track(
        dataset_name=DATASET_IBM,
        train_df=ibm_tr,
        test_df=ibm_te,
        feature_cols=manifest["ibm_telco"]["feature_cols"],
        num_cols=manifest["ibm_telco"]["numeric_cols"],
        cat_cols=manifest["ibm_telco"]["categorical_cols"],
        duration_col=manifest["ibm_telco"]["duration_col"],
        cox_excluded_cols=manifest["ibm_telco"]["cox_excluded_cols"],
        km_group_cols=["Contract", "InternetService", "PaymentMethod"],
    )

    c2c_summary = _run_within_dataset_track(
        dataset_name=DATASET_CELL2CELL,
        train_df=c2c_tr,
        test_df=c2c_te,
        feature_cols=manifest["cell2cell"]["feature_cols"],
        num_cols=manifest["cell2cell"]["numeric_cols"],
        cat_cols=manifest["cell2cell"]["categorical_cols"],
        duration_col=manifest["cell2cell"]["duration_col"],
        cox_excluded_cols=manifest["cell2cell"]["cox_excluded_cols"],
        km_group_cols=["CreditRating", "PrizmCode", "HandsetWebCapable"],
    )

    cross_summary = _run_cross_dataset_track(
        ibm_tr_sh=ibm_tr_sh,
        ibm_te_sh=ibm_te_sh,
        c2c_tr_sh=c2c_tr_sh,
        c2c_te_sh=c2c_te_sh,
        shared_num=manifest["shared"]["numeric_cols"],
        shared_cat=manifest["shared"]["categorical_cols"],
        shared_cols=manifest["shared"]["feature_cols"],
    )

    elapsed = round(time.perf_counter() - t0, 2)
    master_summary = {
        "pipeline_runtime_seconds": elapsed,
        "random_seed": RANDOM_SEED,
        "data_validation": manifest["validation"],
        "cell2cell_empirical_retention": manifest["cell2cell"]["retention_empirical_stats"],
        "within_dataset": {
            DATASET_IBM: ibm_summary,
            DATASET_CELL2CELL: c2c_summary,
        },
        "cross_dataset": cross_summary,
    }
    write_json(OUTPUTS_DIR / "summary_metrics.json", master_summary)
    generate_evaluation_summary_md()
    print(f"\nFull pipeline completed in {elapsed}s.")
    return master_summary


if __name__ == "__main__":
    run_all()
