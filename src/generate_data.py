import os
import numpy as np
import pandas as pd
from src.config.config import DATA_RAW_PATH, INFERENCE_INPUT_PATH


def generate_data(n_rows: int = 1000, random_state: int = 42):
    """Create reproducible synthetic training and inference CSV files."""
    rng = np.random.default_rng(random_state)
    age = rng.integers(18, 75, n_rows)
    tenure = rng.integers(1, 73, n_rows)
    charges = rng.integers(20, 151, n_rows)
    contract = rng.choice(["Monthly", "Yearly", "Two Year"], n_rows, p=[0.55, 0.30, 0.15])

    # Simple synthetic rule: monthly contracts, short tenure and high charges
    # increase the probability of churn. Randomness keeps the task non-deterministic per row.
    probability = (
        0.10
        + (contract == "Monthly") * 0.35
        + (tenure < 12) * 0.20
        + (charges > 100) * 0.10
    )
    probability = np.clip(probability, 0.02, 0.90)
    churn = np.where(rng.random(n_rows) < probability, "Yes", "No")

    training = pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": charges,
        "contract_type": contract,
        "churn": churn,
    })

    inference = pd.DataFrame({
        "age": [24, 46, 35],
        "tenure_months": [3, 48, 18],
        "monthly_charges": [125, 65, 95],
        "contract_type": ["Monthly", "Two Year", "Yearly"],
    })

    os.makedirs(os.path.dirname(DATA_RAW_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(INFERENCE_INPUT_PATH), exist_ok=True)
    training.to_csv(DATA_RAW_PATH, index=False)
    inference.to_csv(INFERENCE_INPUT_PATH, index=False)
    print(f"Synthetic training data saved: {DATA_RAW_PATH} ({len(training)} rows)")
    print(f"New customer data saved: {INFERENCE_INPUT_PATH}")
    return training


if __name__ == "__main__":
    generate_data()
