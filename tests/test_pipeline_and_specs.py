from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest

from src.common.config import (
    DATA_PROCESSED_DIR,
    DATASET_CELL2CELL,
    DATASET_IBM,
    DOCS_DIR,
    FIDELITY_SAMPLE_SIZE,
    METRICS_DIR,
    MODEL_CARDS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    TARGET_FLESCH_READING_EASE,
    TARGET_SCREEN_LOAD_SECONDS,
)
from src.common.io_utils import read_json
from src.common.schema import validate_unified_records
from src.data_pipeline.prepare import C2C_LEAKAGE_PROXY_COLS
from src.explanations.nlg import check_sentence_faithfulness, score_flesch_reading_ease
from src.recommendations.engine import CostAssumptions, compute_expected_saving


def _require_artifacts() -> None:
    if not (OUTPUTS_DIR / "summary_metrics.json").exists():
        pytest.skip("Pipeline artifacts not generated yet; run `python -m src.pipeline.run_all` first.")


def test_component1_splits_no_leakage_and_docs():
    _require_artifacts()
    manifest = read_json(DATA_PROCESSED_DIR / "split_manifest.json")
    val = manifest["validation"]

    assert val["validation_passed"] is True
    assert val["ibm_train_rows"] + val["ibm_test_rows"] == 7043
    assert val["c2c_train_rows"] + val["c2c_test_rows"] == 51047

    ibm_tr = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_train_native.parquet")
    ibm_te = pd.read_parquet(DATA_PROCESSED_DIR / "ibm_test_native.parquet")
    c2c_tr = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_train_native.parquet")
    c2c_te = pd.read_parquet(DATA_PROCESSED_DIR / "c2c_test_native.parquet")

    assert set(ibm_tr["customer_id"]).isdisjoint(set(ibm_te["customer_id"]))
    assert set(c2c_tr["customer_id"]).isdisjoint(set(c2c_te["customer_id"]))

    for proxy in C2C_LEAKAGE_PROXY_COLS:
        assert proxy not in manifest["cell2cell"]["feature_cols"]
        assert proxy not in c2c_tr.columns

    assert (DOCS_DIR / "data_dictionary.md").exists()
    assert (DOCS_DIR / "alignment_issues.md").exists()


def test_component2_models_calibration_survival_and_cards():
    _require_artifacts()
    summary = read_json(OUTPUTS_DIR / "summary_metrics.json")

    for ds in (DATASET_IBM, DATASET_CELL2CELL):
        bench = pd.read_csv(METRICS_DIR / f"{ds}_model_benchmarks.csv")
        portfolio_models = set(bench[bench["stage"] == "portfolio_best_per_family"]["model"])
        assert {"logistic_regression", "random_forest", "xgboost", "lightgbm"} == portfolio_models

        cox = summary["within_dataset"][ds]["cox_diagnostics"]
        assert cox["test_c_index"] > 0.5
        assert cox["ph_covariates_tested"] > 0
        assert (MODEL_CARDS_DIR / f"{ds}_model_card.md").exists()

    cross = pd.read_csv(METRICS_DIR / "cross_dataset_transfer.csv")
    assert set(cross["direction"]) == {"ibm_to_cell2cell", "cell2cell_to_ibm"}
    assert (MODEL_CARDS_DIR / "cross_transfer_ibm_to_cell2cell_model_card.md").exists()
    assert (MODEL_CARDS_DIR / "cross_transfer_cell2cell_to_ibm_model_card.md").exists()


def test_component3_explanations_recombination_faithfulness_and_readability():
    _require_artifacts()
    summary = read_json(OUTPUTS_DIR / "summary_metrics.json")

    for ds in (DATASET_IBM, DATASET_CELL2CELL):
        xai = summary["within_dataset"][ds]["xai_summary"]
        assert xai["sign_faithfulness_rate_pct"] == 100.0
        assert xai["mean_flesch_reading_ease"] > TARGET_FLESCH_READING_EASE
        assert xai["n_lime_compared"] >= 50

        df = pd.read_parquet(OUTPUTS_DIR / f"{ds}_unified_test.parquet")
        for _, row in df.head(40).iterrows():
            reasons = json.loads(row["top_reasons_json"])
            assert len(reasons) >= 1
            for r in reasons:
                assert not r["feature"].startswith(("cat__", "num__", "Contract_", "PaymentMethod_"))
            assert check_sentence_faithfulness(row["explanation_text"], reasons)
            assert score_flesch_reading_ease(row["explanation_text"]) > 55.0


def test_component4_unified_schema_savings_and_sensitivity():
    _require_artifacts()
    summary = read_json(OUTPUTS_DIR / "summary_metrics.json")
    assumptions = CostAssumptions()

    for ds in (DATASET_IBM, DATASET_CELL2CELL):
        df = pd.read_parquet(OUTPUTS_DIR / f"{ds}_unified_test.parquet")
        validate_unified_records(df)

        sample = df.head(30)
        cv_calc, sav_calc = compute_expected_saving(
            sample["churn_probability"],
            sample["monthly_billing"],
            sample["estimated_remaining_months"],
            assumptions=assumptions,
        )
        assert (abs(sample["customer_value"].to_numpy() - cv_calc) < 0.1).all()
        assert (abs(sample["expected_saving"].to_numpy() - sav_calc) < 0.1).all()

        comp = summary["within_dataset"][ds]["recommendation_baseline_comparison"]
        assert comp["cost_aware_projected_saving"] >= comp["naive_projected_saving"]

        sens = pd.read_csv(METRICS_DIR / f"{ds}_sensitivity.csv")
        assert len(sens) >= 12


def test_component5_streamlit_screens_load_time_and_20_customer_fidelity():
    _require_artifacts()
    from streamlit.testing.v1 import AppTest

    app_path = str(PROJECT_ROOT / "app" / "streamlit_app.py")

    at = AppTest.from_file(app_path, default_timeout=15)
    t0 = time.perf_counter()
    at.run()
    first_elapsed = time.perf_counter() - t0
    assert not at.exception, f"Streamlit exception on Lookup screen: {at.exception}"

    t1 = time.perf_counter()
    at.run()
    warm_lookup_seconds = time.perf_counter() - t1
    assert warm_lookup_seconds < TARGET_SCREEN_LOAD_SECONDS, f"Lookup screen load took {warm_lookup_seconds:.2f}s"

    at.radio(key="nav_screen").set_value("Performance Overview")
    t2 = time.perf_counter()
    at.run()
    perf_elapsed = time.perf_counter() - t2
    assert not at.exception, f"Streamlit exception on Performance screen: {at.exception}"
    assert perf_elapsed < TARGET_SCREEN_LOAD_SECONDS, f"Performance screen load took {perf_elapsed:.2f}s"

    at.radio(key="nav_screen").set_value("Customer Lookup").run()
    at.text_input(key=f"search_cid_{DATASET_IBM}").set_value("UNKNOWN_CUSTOMER_999999").run()
    assert not at.exception
    assert len(at.warning) >= 1

    at_wi = AppTest.from_file(app_path, default_timeout=15)
    at_wi.run()
    first_cid = str(
        pd.read_parquet(OUTPUTS_DIR / f"{DATASET_IBM}_unified_test.parquet")
        .sort_values("expected_saving", ascending=False)["customer_id"]
        .iloc[0]
    )
    at_wi.slider(key=f"wi_ten_{first_cid}").set_value(60)
    at_wi.button(key=f"btn_wi_{first_cid}").click().run()
    assert not at_wi.exception
    assert "Simulated What-If Estimate" in "\n".join(m.value for m in at_wi.markdown)

    for ds in (DATASET_IBM, DATASET_CELL2CELL):
        unified = pd.read_parquet(OUTPUTS_DIR / f"{ds}_unified_test.parquet")
        sample_20 = unified.sort_values("expected_saving", ascending=False).head(FIDELITY_SAMPLE_SIZE)

        at_ds = AppTest.from_file(app_path, default_timeout=15)
        at_ds.run()
        at_ds.selectbox(key="lookup_dataset").set_value(ds).run()

        for _, row in sample_20.iterrows():
            cid = str(row["customer_id"])
            at_ds.text_input(key=f"search_cid_{ds}").set_value(cid).run()
            assert not at_ds.exception
            rendered_html = "\n".join(m.value for m in at_ds.markdown)
            assert f"{float(row['churn_probability']) * 100:.1f}%" in rendered_html
            assert row["explanation_text"] in rendered_html
            assert row["offer_level"] in rendered_html
            assert f"£{float(row['expected_saving']):,.2f}" in rendered_html
