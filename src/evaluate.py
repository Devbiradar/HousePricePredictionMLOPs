import pandas as pd
import joblib
import json
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import mlflow

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def evaluate():
    # Load data
    test = pd.read_csv("data/processed/test.csv")
    X_test = test.drop("MedHouseVal", axis=1)
    y_test = test["MedHouseVal"]

    # Load model
    model_path = "models/model.joblib"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model = joblib.load(model_path)
    
    # Predict
    predictions = model.predict(X_test)
    
    # Calculate metrics
    rmse, mae, r2 = eval_metrics(y_test, predictions)
    
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2_score": r2
    }
    
    # Save metrics
    os.makedirs("eval_results", exist_ok=True)
    with open("eval_results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    
    print("Evaluation complete. Metrics saved to eval_results/metrics.json")
    print(json.dumps(metrics, indent=4))

    # Log to MLflow (optional, if we want a separate eval run or just to ensure it's there)
    # Usually training logs it, but this confirms the final artifact's performance.
    # We won't start a new run here to avoid clutter, assuming train.py logged the best run.

if __name__ == "__main__":
    evaluate()
