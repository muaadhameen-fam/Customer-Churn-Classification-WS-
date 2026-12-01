import pandas as pd
from sklearn.model_selection import train_test_split
from src.config.config import TARGET_COL, FEATURE_COLS


def prepare_features(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Separate input columns and target, then create train/test sets."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
