"""Central place for project paths and column names."""
#"testt"
DATA_RAW_PATH = "data/raw/customers.csv"
INFERENCE_INPUT_PATH = "data/inference/new_customers.csv"
INFERENCE_OUTPUT_PATH = "outputs/churn_predictions.csv"
MODEL_PATH = "models/random_forest_classifier.pkl"
EVALUATION_PATH = "outputs/evaluation.txt"
TARGET_COL = "churn"
FEATURE_COLS = ["age", "tenure_months", "monthly_charges", "contract_type"]
