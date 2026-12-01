import os
import joblib
import pandas as pd
from src.config.config import MODEL_PATH, INFERENCE_INPUT_PATH, INFERENCE_OUTPUT_PATH


def run_inference(model_path: str = MODEL_PATH, input_path: str = INFERENCE_INPUT_PATH,
                  output_path: str = INFERENCE_OUTPUT_PATH):
    """Load unseen customer rows, predict churn, and save the result CSV."""
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run training first.")
    model = joblib.load(model_path)
    customers = pd.read_csv(input_path)
    customers["predicted_churn"] = model.predict(customers)
    customers["churn_probability"] = model.predict_proba(customers)[:, 1]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    customers.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    print(customers)
    return customers
