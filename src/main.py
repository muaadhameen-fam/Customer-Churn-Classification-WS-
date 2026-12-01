from src.generate_data import generate_data
from src.data_preprocessing import preprocess_run
from src.feature_engineering import prepare_features
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.run_inference import run_inference
from src.config.config import MODEL_PATH
from src.utils.logger import get_logger

logger = get_logger("CustomerChurnClassification")


def main():
    logger.info("Starting customer churn classification pipeline")
    generate_data()
    logger.info("Synthetic CSV data generated")

    df = preprocess_run()
    logger.info("Data preprocessing completed")

    X_train, X_test, y_train, y_test = prepare_features(df)
    logger.info("Features prepared and train/test split completed")

    model = train_model(X_train, y_train, model_path=MODEL_PATH)
    logger.info("Model training completed")

    evaluate_model(model, X_test, y_test)
    logger.info("Model evaluation completed")

    run_inference()
    logger.info("Inference completed; predictions saved")
    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()
