import pandas as pd
from src.config.config import DATA_RAW_PATH


def preprocess_run(input_path: str = DATA_RAW_PATH) -> pd.DataFrame:
    """Read the generated CSV and perform basic cleaning."""
    df = pd.read_csv(input_path)
    df = df.dropna().drop_duplicates()
    return df
