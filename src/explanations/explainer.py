from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.explanations.nlg import (
    check_sentence_faithfulness,
    generate_plain_explanation,
    score_flesch_reading_ease,
)


def _extract_positive_class_shap(raw_values: Any) -> np.ndarray:
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
        return arr
    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


def aggregate_encoded_contributions(
    contributions: np.ndarray,
    encoded_feature_names: list[str],
    encoded_to_parent: dict[str, str],
    raw_row: pd.Series,
) -> list[dict[str, Any]]:
    parent_totals: dict[str, float] = {}
    for idx, enc_name in enumerate(encoded_feature_names):
        parent = encoded_to_parent.get(enc_name, enc_name)
        parent_totals[parent] = parent_totals.get(parent, 0.0) + float(contributions[idx])

    ranked = sorted(parent_totals.items(), key=lambda kv: abs(kv[1]), reverse=True)
    results: list[dict[str, Any]] = []
    for feat, val in ranked:
        raw_val = raw_row[feat] if feat in raw_row.index else None
        if isinstance(raw_val, (np.generic,)):
            raw_val = raw_val.item()
        results.append({
            "feature": feat,
            "raw_value": raw_val,
            "contribution": round(float(val), 5),
            "direction": "higher_risk" if val > 0 else ("lower_risk" if val < 0 else "neutral"),
        })
    return results


def build_shap_explainer(base_estimator: Any, X_bg_transformed: np.ndarray, model_type: str) -> Any:
    if model_type in {"random_forest", "xgboost", "lightgbm", "decision_tree"}:
        return shap.TreeExplainer(base_estimator)
    if model_type == "logistic_regression":
        return shap.LinearExplainer(base_estimator, X_bg_transformed)
    return shap.Explainer(base_estimator, X_bg_transformed)


def compute_shap_matrix(
    explainer: Any,
    X_transformed: np.ndarray,
    model_type: str,
) -> np.ndarray:
    if model_type == "logistic_regression":
        raw = explainer.shap_values(X_transformed)
        return _extract_positive_class_shap(raw)
    if model_type in {"random_forest", "xgboost", "lightgbm", "decision_tree"}:
        try:
            raw = explainer.shap_values(X_transformed, check_additivity=False)
            return _extract_positive_class_shap(raw)
        except TypeError:
            pass
    raw = explainer.shap_values(X_transformed)
    return _extract_positive_class_shap(raw)


def compute_lime_parent_ranking(
    lime_explainer: LimeTabularExplainer,
    x_row_transformed: np.ndarray,
    predict_fn: Any,
    encoded_feature_names: list[str],
    encoded_to_parent: dict[str, str],
    raw_row: pd.Series,
    num_features: int | None = None,
) -> list[dict[str, Any]]:
    k = num_features or min(len(encoded_feature_names), 25)
    exp = lime_explainer.explain_instance(
        data_row=x_row_transformed,
        predict_fn=predict_fn,
        num_features=k,
        labels=(1,),
        num_samples=400,
    )
    local_weights = dict(exp.local_exp.get(1, []))
    vec = np.zeros(len(encoded_feature_names), dtype=float)
    for feat_idx, weight in local_weights.items():
        if 0 <= feat_idx < len(vec):
            vec[feat_idx] = float(weight)

    return aggregate_encoded_contributions(
        vec,
        encoded_feature_names=encoded_feature_names,
        encoded_to_parent=encoded_to_parent,
        raw_row=raw_row,
    )


def compute_top3_agreement(
    shap_reasons: list[dict[str, Any]],
    lime_reasons: list[dict[str, Any]],
) -> dict[str, Any]:
    s_top3 = {r["feature"]: r["direction"] for r in shap_reasons[:3]}
    l_top3 = {r["feature"]: r["direction"] for r in lime_reasons[:3]}

    shared_feats = set(s_top3.keys()) & set(l_top3.keys())
    same_direction_matches = sum(1 for f in shared_feats if s_top3[f] == l_top3[f])
    agreement_pct = 100.0 * same_direction_matches / 3.0
    return {
        "matched_count_out_of_3": int(same_direction_matches),
        "agreement_pct": round(agreement_pct, 2),
        "exact_top3_dir_match": same_direction_matches == 3,
    }


def explain_cohort(
    base_estimator: Any,
    calibrated_predict_fn: Any,
    preprocessor: Any,
    model_type: str,
    X_train_raw: pd.DataFrame,
    X_eval_raw: pd.DataFrame,
    probs_eval: np.ndarray,
    encoded_to_parent: dict[str, str],
    lime_sample_size: int = 100,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray, list[str]]:
    X_train_enc = preprocessor.transform(X_train_raw)
    X_eval_enc = preprocessor.transform(X_eval_raw)
    if hasattr(X_train_enc, "toarray"):
        X_train_enc = X_train_enc.toarray()
    if hasattr(X_eval_enc, "toarray"):
        X_eval_enc = X_eval_enc.toarray()

    encoded_names = list(preprocessor.get_feature_names_out())

    rng = np.random.default_rng(random_seed)
    bg_idx = rng.choice(len(X_train_enc), size=min(200, len(X_train_enc)), replace=False)
    X_bg = X_train_enc[bg_idx]

    shap_explainer = build_shap_explainer(base_estimator, X_bg, model_type=model_type)
    shap_matrix = compute_shap_matrix(shap_explainer, X_eval_enc, model_type=model_type)

    lime_bg_idx = rng.choice(len(X_train_enc), size=min(1000, len(X_train_enc)), replace=False)
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_enc[lime_bg_idx],
        feature_names=encoded_names,
        class_names=["Stay", "Churn"],
        mode="classification",
        discretize_continuous=True,
        random_state=random_seed,
    )

    n_eval = len(X_eval_raw)
    lime_indices = set(
        rng.choice(n_eval, size=min(lime_sample_size, n_eval), replace=False).tolist()
    )

    records: list[dict[str, Any]] = []
    flesch_scores: list[float] = []
    faithful_flags: list[bool] = []
    agreement_pcts: list[float] = []
    top3_match_counts: list[int] = []

    for i in range(n_eval):
        raw_row = X_eval_raw.iloc[i]
        shap_reasons = aggregate_encoded_contributions(
            shap_matrix[i],
            encoded_feature_names=encoded_names,
            encoded_to_parent=encoded_to_parent,
            raw_row=raw_row,
        )
        top5 = shap_reasons[:5]
        text = generate_plain_explanation(top5, churn_probability=float(probs_eval[i]), max_items=3)
        faithful = check_sentence_faithfulness(text, top5, max_items=3)
        flesch = score_flesch_reading_ease(text)

        faithful_flags.append(faithful)
        flesch_scores.append(flesch)

        lime_agree = None
        if i in lime_indices:
            lime_reasons = compute_lime_parent_ranking(
                lime_explainer=lime_explainer,
                x_row_transformed=X_eval_enc[i],
                predict_fn=calibrated_predict_fn,
                encoded_feature_names=encoded_names,
                encoded_to_parent=encoded_to_parent,
                raw_row=raw_row,
            )
            agr = compute_top3_agreement(top5, lime_reasons)
            agreement_pcts.append(agr["agreement_pct"])
            top3_match_counts.append(agr["matched_count_out_of_3"])
            lime_agree = agr["agreement_pct"]

        records.append({
            "top_reasons_json": json.dumps(top5),
            "explanation_text": text,
            "flesch_reading_ease": round(flesch, 2),
            "sign_faithful": bool(faithful),
            "lime_top3_agreement_pct": lime_agree,
        })

    summary = {
        "n_explained": n_eval,
        "n_lime_compared": len(agreement_pcts),
        "mean_top3_direction_agreement_pct": round(float(np.mean(agreement_pcts)), 2) if agreement_pcts else 0.0,
        "mean_matched_features_out_of_3": round(float(np.mean(top3_match_counts)), 2) if top3_match_counts else 0.0,
        "sign_faithfulness_rate_pct": round(100.0 * float(np.mean(faithful_flags)), 2),
        "mean_flesch_reading_ease": round(float(np.mean(flesch_scores)), 2),
        "min_flesch_reading_ease": round(float(np.min(flesch_scores)), 2),
        "pct_above_target_60": round(100.0 * float(np.mean(np.array(flesch_scores) > 60.0)), 2),
    }

    return pd.DataFrame(records), summary, shap_matrix, encoded_names
