from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.common.config import CV_FOLDS, RANDOM_SEED
from src.modelling.metrics_and_cards import evaluate_binary_predictions


IMBALANCE_STRATEGIES = ("none", "class_weight", "smote", "smote_enn")
MODEL_PORTFOLIO = ("logistic_regression", "random_forest", "xgboost", "lightgbm")
BASELINE_REFERENCE_MODELS = ("logistic_regression", "decision_tree")


@dataclass
class CalibratedPipelineBundle:

    dataset_name: str
    track_name: str
    model_name: str
    imbalance_strategy: str
    calibration_method: str
    preprocessor: Any
    base_estimator: Any
    calibrator: Any | None
    feature_names_raw: list[str]
    encoded_to_parent: dict[str, str]

    def predict_raw_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        X_enc = self.preprocessor.transform(X_raw[self.feature_names_raw])
        if hasattr(X_enc, "toarray"):
            X_enc = X_enc.toarray()
        return self.base_estimator.predict_proba(X_enc)[:, 1]

    def predict_calibrated_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        raw_p = self.predict_raw_proba(X_raw)
        return apply_calibrator(raw_p, self.calibrator, self.calibration_method)

    def predict_calibrated_proba_matrix_from_encoded(self, X_enc: np.ndarray) -> np.ndarray:
        raw_p = self.base_estimator.predict_proba(X_enc)[:, 1]
        cal_p = apply_calibrator(raw_p, self.calibrator, self.calibration_method)
        cal_p = np.clip(cal_p, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - cal_p, cal_p])


def _make_estimator(
    model_name: str,
    imbalance_strategy: str,
    pos_weight: float = 1.0,
    params_override: dict[str, Any] | None = None,
) -> Any:
    use_cw = imbalance_strategy == "class_weight"
    ov = params_override or {}

    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=ov.get("max_depth", 6),
            min_samples_leaf=ov.get("min_samples_leaf", 20),
            class_weight="balanced" if use_cw else None,
            random_state=RANDOM_SEED,
        )
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=ov.get("C", 1.0),
            max_iter=1500,
            class_weight="balanced" if use_cw else None,
            random_state=RANDOM_SEED,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=ov.get("n_estimators", 220),
            max_depth=ov.get("max_depth", 12),
            min_samples_leaf=ov.get("min_samples_leaf", 5),
            class_weight="balanced_subsample" if use_cw else None,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=ov.get("n_estimators", 240),
            max_depth=ov.get("max_depth", 4),
            learning_rate=ov.get("learning_rate", 0.05),
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=ov.get("reg_lambda", 1.5),
            scale_pos_weight=pos_weight if use_cw else 1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=ov.get("n_estimators", 240),
            num_leaves=ov.get("num_leaves", 31),
            learning_rate=ov.get("learning_rate", 0.05),
            min_child_samples=ov.get("min_child_samples", 25),
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced" if use_cw else None,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def _resample_training_fold(
    X_enc: np.ndarray,
    y_arr: np.ndarray,
    imbalance_strategy: str,
) -> tuple[np.ndarray, np.ndarray]:
    if imbalance_strategy == "smote":
        sampler = SMOTE(random_state=RANDOM_SEED)
        return sampler.fit_resample(X_enc, y_arr)
    if imbalance_strategy == "smote_enn":
        sampler = SMOTEENN(
            smote=SMOTE(random_state=RANDOM_SEED),
            enn=EditedNearestNeighbours(n_jobs=-1),
            random_state=RANDOM_SEED,
        )
        return sampler.fit_resample(X_enc, y_arr)
    return X_enc, y_arr


def _fit_calibrator(raw_probs: np.ndarray, y_true: np.ndarray, method: str) -> Any | None:
    p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    if method == "none":
        return None
    if method == "platt":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000, random_state=RANDOM_SEED)
        lr.fit(logits, y_true)
        return lr
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p, y_true)
        return iso
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(raw_probs: np.ndarray, calibrator: Any | None, method: str) -> np.ndarray:
    p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    if method == "none" or calibrator is None:
        return p
    if method == "platt":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return np.clip(calibrator.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)
    if method == "isotonic":
        return np.clip(calibrator.predict(p), 1e-6, 1.0 - 1e-6)
    raise ValueError(f"Unknown calibration method: {method}")


def _build_cv_fold_cache(
    preprocessor_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    imbalance_strategy: str,
    n_splits: int = CV_FOLDS,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []

    for tr_idx, va_idx in skf.split(X_train, y_train):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_va = X_train.iloc[va_idx]

        prep = preprocessor_factory()
        X_tr_enc = prep.fit_transform(X_tr, y_tr)
        X_va_enc = prep.transform(X_va)
        if hasattr(X_tr_enc, "toarray"):
            X_tr_enc = X_tr_enc.toarray()
        if hasattr(X_va_enc, "toarray"):
            X_va_enc = X_va_enc.toarray()

        X_tr_res, y_tr_res = _resample_training_fold(X_tr_enc, y_tr, imbalance_strategy)
        pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        folds.append((X_tr_res, y_tr_res, X_va_enc, va_idx, pos_w))

    return folds


def _cross_validate_oof(
    preprocessor_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_name: str,
    imbalance_strategy: str,
    params_override: dict[str, Any] | None = None,
    n_splits: int = CV_FOLDS,
    cached_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> np.ndarray:
    folds = cached_folds or _build_cv_fold_cache(
        preprocessor_factory, X_train, y_train, imbalance_strategy, n_splits=n_splits
    )
    oof_probs = np.zeros(len(X_train), dtype=float)

    for X_tr_res, y_tr_res, X_va_enc, va_idx, pos_w in folds:
        est = _make_estimator(model_name, imbalance_strategy, pos_weight=pos_w, params_override=params_override)
        est.fit(X_tr_res, y_tr_res)
        oof_probs[va_idx] = est.predict_proba(X_va_enc)[:, 1]

    return oof_probs


def tune_hyperparameters_cv(
    preprocessor_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_name: str,
    imbalance_strategy: str,
    cached_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> tuple[dict[str, Any], float]:
    search_space: dict[str, list[dict[str, Any]]] = {
        "decision_tree": [{"max_depth": 5, "min_samples_leaf": 20}],
        "logistic_regression": [{"C": 0.25}, {"C": 1.0}, {"C": 3.0}],
        "random_forest": [
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5},
            {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 3},
        ],
        "xgboost": [
            {"n_estimators": 220, "max_depth": 3, "learning_rate": 0.05, "reg_lambda": 2.0},
            {"n_estimators": 260, "max_depth": 5, "learning_rate": 0.05, "reg_lambda": 1.5},
        ],
        "lightgbm": [
            {"n_estimators": 220, "num_leaves": 23, "learning_rate": 0.05, "min_child_samples": 30},
            {"n_estimators": 260, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 20},
        ],
    }

    best_params: dict[str, Any] = {}
    best_pr_auc = -1.0
    tune_folds = 3 if len(X_train) > 15_000 else CV_FOLDS
    for cand in search_space.get(model_name, [{}]):
        oof = _cross_validate_oof(
            preprocessor_factory,
            X_train,
            y_train,
            model_name,
            imbalance_strategy,
            params_override=cand,
            n_splits=tune_folds,
            cached_folds=cached_folds,
        )
        metrics = evaluate_binary_predictions(y_train, oof)
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_params = cand
    return best_params, best_pr_auc


def run_benchmark_and_select(
    dataset_name: str,
    track_name: str,
    preprocessor_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    encoded_to_parent_builder: Callable[[Any], dict[str, str]],
    include_decision_tree_baseline: bool = True,
) -> tuple[pd.DataFrame, dict[str, CalibratedPipelineBundle], CalibratedPipelineBundle, list[dict[str, Any]]]:
    experiment_rows: list[dict[str, Any]] = []
    experiment_logs: list[dict[str, Any]] = []

    if include_decision_tree_baseline:
        for base_model in BASELINE_REFERENCE_MODELS:
            oof = _cross_validate_oof(preprocessor_factory, X_train, y_train, base_model, "none")
            cv_m = evaluate_binary_predictions(y_train, oof)
            prep = preprocessor_factory()
            X_tr_enc = prep.fit_transform(X_train, y_train)
            X_te_enc = prep.transform(X_test)
            if hasattr(X_tr_enc, "toarray"):
                X_tr_enc = X_tr_enc.toarray()
            if hasattr(X_te_enc, "toarray"):
                X_te_enc = X_te_enc.toarray()
            est = _make_estimator(base_model, "none")
            est.fit(X_tr_enc, y_train)
            te_p = est.predict_proba(X_te_enc)[:, 1]
            te_m = evaluate_binary_predictions(y_test, te_p)
            experiment_rows.append({
                "dataset": dataset_name,
                "track": track_name,
                "stage": "baseline_reference",
                "model": base_model,
                "imbalance": "none",
                "calibration": "none",
                "cv_pr_auc": cv_m["pr_auc"],
                "cv_brier": cv_m["brier_score"],
                "test_pr_auc": te_m["pr_auc"],
                "test_brier": te_m["brier_score"],
                "test_roc_auc": te_m["roc_auc"],
                "test_f1_churn": te_m["f1_churn"],
                "test_accuracy_secondary": te_m["accuracy_secondary"],
            })

    tune_n_splits = 3 if len(X_train) > 15_000 else CV_FOLDS
    oof_fold_cache: dict[str, list[Any]] = {}
    tune_fold_cache: dict[str, list[Any]] = {}
    for imb in IMBALANCE_STRATEGIES:
        oof_fold_cache[imb] = _build_cv_fold_cache(preprocessor_factory, X_train, y_train, imb, n_splits=CV_FOLDS)
        tune_fold_cache[imb] = (
            oof_fold_cache[imb]
            if tune_n_splits == CV_FOLDS
            else _build_cv_fold_cache(preprocessor_factory, X_train, y_train, imb, n_splits=tune_n_splits)
        )

    best_cv_score = -1.0
    best_cfg: dict[str, Any] = {}
    best_oof_per_model: dict[str, dict[str, Any]] = {}

    for model_name in MODEL_PORTFOLIO:
        best_model_pr = -1.0
        for imb in IMBALANCE_STRATEGIES:
            tuned_params, _ = tune_hyperparameters_cv(
                preprocessor_factory,
                X_train,
                y_train,
                model_name,
                imb,
                cached_folds=tune_fold_cache[imb],
            )
            oof_raw = _cross_validate_oof(
                preprocessor_factory,
                X_train,
                y_train,
                model_name,
                imb,
                params_override=tuned_params,
                cached_folds=oof_fold_cache[imb],
            )
            cv_raw_m = evaluate_binary_predictions(y_train, oof_raw)

            skf_cal = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
            cal_eval: dict[str, dict[str, Any]] = {"none": cv_raw_m}
            for cal_method in ("platt", "isotonic"):
                cal_oof = np.zeros_like(oof_raw)
                for c_tr, c_va in skf_cal.split(oof_raw.reshape(-1, 1), y_train):
                    c_obj = _fit_calibrator(oof_raw[c_tr], y_train[c_tr], cal_method)
                    cal_oof[c_va] = apply_calibrator(oof_raw[c_va], c_obj, cal_method)
                cal_eval[cal_method] = evaluate_binary_predictions(y_train, cal_oof)

            best_cal = min(("none", "platt", "isotonic"), key=lambda m: cal_eval[m]["brier_score"])
            if best_cal == "none" and imb in {"class_weight", "smote", "smote_enn"}:
                best_cal = min(("platt", "isotonic"), key=lambda m: cal_eval[m]["brier_score"])

            cv_sel = cal_eval[best_cal]
            experiment_logs.append({
                "dataset": dataset_name,
                "track": track_name,
                "model": model_name,
                "imbalance": imb,
                "tuned_params": tuned_params,
                "selected_calibration": best_cal,
                "cv_raw_brier": cv_raw_m["brier_score"],
                "cv_calibrated_brier": cv_sel["brier_score"],
                "cv_pr_auc": cv_sel["pr_auc"],
                "random_seed": RANDOM_SEED,
                "cv_folds": CV_FOLDS,
            })

            selection_score = cv_sel["pr_auc"] - 0.15 * cv_sel["brier_score"]
            if cv_sel["pr_auc"] > best_model_pr:
                best_model_pr = cv_sel["pr_auc"]
                best_oof_per_model[model_name] = {
                    "imbalance": imb,
                    "params": tuned_params,
                    "calibration": best_cal,
                    "oof_raw": oof_raw,
                    "cv_metrics": cv_sel,
                    "selection_score": selection_score,
                }

            if selection_score > best_cv_score:
                best_cv_score = selection_score
                best_cfg = {
                    "model_name": model_name,
                    "imbalance": imb,
                    "params": tuned_params,
                    "calibration": best_cal,
                    "oof_raw": oof_raw,
                    "cv_metrics": cv_sel,
                }

    fitted_bundles: dict[str, CalibratedPipelineBundle] = {}
    best_overall_bundle: CalibratedPipelineBundle | None = None

    for model_name, info in best_oof_per_model.items():
        prep = preprocessor_factory()
        X_tr_enc = prep.fit_transform(X_train, y_train)
        if hasattr(X_tr_enc, "toarray"):
            X_tr_enc = X_tr_enc.toarray()

        X_tr_res, y_tr_res = _resample_training_fold(X_tr_enc, y_train, info["imbalance"])
        pos_w = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        est = _make_estimator(
            model_name,
            info["imbalance"],
            pos_weight=pos_w,
            params_override=info["params"],
        )
        est.fit(X_tr_res, y_tr_res)

        cal_obj = _fit_calibrator(info["oof_raw"], y_train, info["calibration"])
        enc_to_parent = encoded_to_parent_builder(prep)

        bundle = CalibratedPipelineBundle(
            dataset_name=dataset_name,
            track_name=track_name,
            model_name=model_name,
            imbalance_strategy=info["imbalance"],
            calibration_method=info["calibration"],
            preprocessor=prep,
            base_estimator=est,
            calibrator=cal_obj,
            feature_names_raw=list(X_train.columns),
            encoded_to_parent=enc_to_parent,
        )
        fitted_bundles[model_name] = bundle

        raw_te = bundle.predict_raw_proba(X_test)
        cal_te = bundle.predict_calibrated_proba(X_test)
        raw_te_m = evaluate_binary_predictions(y_test, raw_te)
        cal_te_m = evaluate_binary_predictions(y_test, cal_te)

        experiment_rows.append({
            "dataset": dataset_name,
            "track": track_name,
            "stage": "portfolio_best_per_family",
            "model": model_name,
            "imbalance": info["imbalance"],
            "calibration": info["calibration"],
            "cv_pr_auc": info["cv_metrics"]["pr_auc"],
            "cv_brier": info["cv_metrics"]["brier_score"],
            "test_raw_pr_auc": raw_te_m["pr_auc"],
            "test_raw_brier": raw_te_m["brier_score"],
            "test_pr_auc": cal_te_m["pr_auc"],
            "test_brier": cal_te_m["brier_score"],
            "test_roc_auc": cal_te_m["roc_auc"],
            "test_f1_churn": cal_te_m["f1_churn"],
            "test_precision_churn": cal_te_m["precision_churn"],
            "test_recall_churn": cal_te_m["recall_churn"],
            "test_accuracy_secondary": cal_te_m["accuracy_secondary"],
            "is_selected_downstream": model_name == best_cfg["model_name"],
        })

        if model_name == best_cfg["model_name"]:
            best_overall_bundle = bundle

    assert best_overall_bundle is not None
    return pd.DataFrame(experiment_rows), fitted_bundles, best_overall_bundle, experiment_logs
