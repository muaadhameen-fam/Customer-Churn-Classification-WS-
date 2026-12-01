import os
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.config.config import EVALUATION_PATH


def evaluate_model(model, X_test, y_test, output_path: str = EVALUATION_PATH):
    """Evaluate predictions using common classification metrics."""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:\n" + report)
    print("Confusion matrix:\n", matrix)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write("Classification report:\n" + report + "\n")
        file.write("Confusion matrix:\n" + str(matrix) + "\n")
    return {"accuracy": accuracy, "report": report, "confusion_matrix": matrix}
