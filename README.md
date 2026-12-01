# Customer churn classification (starter project)

A small modular machine-learning pipeline that predicts whether a customer will churn.

## How to run

Open the folder that directly contains `main.py` in VS Code or PyCharm.

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

For Mac/Linux, activate with `source venv/bin/activate`.

## Pipeline

1. `src/generate_data.py` creates synthetic customer CSV files.
2. `src/data_preprocessing.py` loads and cleans the training data.
3. `src/feature_engineering.py` prepares features and train/test split.
4. `src/train_model.py` trains a Random Forest classifier.
5. `src/evaluate_model.py` reports accuracy, precision, recall, F1-score and confusion matrix.
6. `src/run_inference.py` predicts churn for new customers and saves a CSV.

## Tests

```bash
pytest
```

## Important note

The data and churn labels are synthetic and generated from simple rules for learning. Results do not represent real customer behaviour.
