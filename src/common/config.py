from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
OUTPUTS_DIR = ARTIFACTS_DIR / "outputs"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

DOCS_DIR = PROJECT_ROOT / "docs"
MODEL_CARDS_DIR = DOCS_DIR / "model_cards"

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DATASET_IBM = "ibm_telco"
DATASET_CELL2CELL = "cell2cell"
DATASET_LABELS = {
    DATASET_IBM: "IBM Telco Customer Churn",
    DATASET_CELL2CELL: "Cell2Cell Telecom Churn",
}

IBM_RAW_FILENAME = "ibm_telco_churn.csv"
CELL2CELL_RAW_FILENAME = "cell2cell_churn.csv"

IBM_CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

CELL2CELL_CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/leylatulu/Telecom-Churn-Analysis/main/cell2celltrain.csv",
    "https://raw.githubusercontent.com/leylatulu/Telecom-Churn-Analysis/master/cell2celltrain.csv",
    "https://raw.githubusercontent.com/dilayapici/Customer-Churn-Analysis/main/cell2celltrain.csv",
    "https://raw.githubusercontent.com/dilayapici/Customer-Churn-Analysis/master/cell2celltrain.csv",
    "https://raw.githubusercontent.com/vuquyen03/Prediction-customer-churn/main/cell2celltrain.csv",
    "https://raw.githubusercontent.com/vuquyen03/Prediction-customer-churn/master/cell2celltrain.csv",
]

DEFAULT_CONTACT_COST = 5.0
DEFAULT_OFFER_COST = 15.0
DEFAULT_OFFER_SUCCESS_RATE = 0.30
DEFAULT_NEGLIGIBLE_SAVING = 0.0
DEFAULT_PREMIUM_QUANTILE = 0.75
DEFAULT_NAIVE_THRESHOLD = 0.50

TARGET_FLESCH_READING_EASE = 60.0
TARGET_SCREEN_LOAD_SECONDS = 3.0
FIDELITY_SAMPLE_SIZE = 20
