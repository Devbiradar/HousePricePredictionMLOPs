import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch_directml
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import json

# Set MLflow experiment
mlflow.set_experiment("HousePricePrediction")

def load_data():
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    X_train = train.drop("MedHouseVal", axis=1)
    y_train = train["MedHouseVal"]
    X_test = test.drop("MedHouseVal", axis=1)
    y_test = test["MedHouseVal"]
    return X_train, y_train, X_test, y_test

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def train_sklearn_model(model, name, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse, mae, r2 = eval_metrics(y_test, predictions)
        
        mlflow.log_param("model_type", name)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        mlflow.sklearn.log_model(model, name)
        print(f"{name} - RMSE: {rmse}, R2: {r2}")
        return rmse, model

# PyTorch Model
class HousePriceNN(nn.Module):
    def __init__(self, input_dim):
        super(HousePriceNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train_pytorch_model(X_train, y_train, X_test, y_test):
    name = "PyTorch_NN_AMD_GPU"
    device = torch_directml.device()
    print(f"Training PyTorch model on device: {device}")
    
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1, 1).to(device)
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32).to(device)
    
    model = HousePriceNN(X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    with mlflow.start_run(run_name=name):
        mlflow.log_param("device", str(device))
        mlflow.log_param("epochs", 100)
        
        for epoch in range(100):
            optimizer.zero_grad()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            predictions = model(X_test_tensor).cpu().numpy().flatten()
            
        rmse, mae, r2 = eval_metrics(y_test, predictions)
        
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.pytorch.log_model(model, name)
        
        print(f"{name} - RMSE: {rmse}, R2: {r2}")
        return rmse, model

def main():
    X_train, y_train, X_test, y_test = load_data()
    
    best_rmse = float("inf")
    best_model = None
    
    # Train Sklearn Models
    models = [
        (LinearRegression(), "LinearRegression"),
        (RandomForestRegressor(n_estimators=100, random_state=42), "RandomForest"),
        (XGBRegressor(objective='reg:squarederror', random_state=42), "XGBoost")
    ]
    
    for model, name in models:
        rmse, trained_model = train_sklearn_model(model, name, X_train, y_train, X_test, y_test)
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = trained_model
            
    # Train PyTorch Model
    rmse_nn, model_nn = train_pytorch_model(X_train, y_train, X_test, y_test)
    if rmse_nn < best_rmse:
        best_rmse = rmse_nn
        best_model = model_nn # Note: Saving PyTorch model as joblib might not work directly, usually handled differently, but for simplicity we'll stick to sklearn best for deployment or handle logic.
        # For this exercise, if NN is best, we'll save it via mlflow logic or just save the state dict. 
        # But to keep inference simple for now, let's prioritize saving the best sklearn model as 'model.joblib' for the API 
        # unless the user strictly wants the NN. We'll save the best sklearn model to 'models/model.joblib' for now.
    
    # Save best sklearn-compatible model for simplicity in API (or handle NN loading in API)
    # Let's save the best model regardless.
    os.makedirs("models", exist_ok=True)
    os.makedirs("metrics", exist_ok=True)
    
    if isinstance(best_model, nn.Module):
        torch.save(best_model.state_dict(), "models/model.pth")
        print("Best model is PyTorch NN. Saved to models/model.pth")
        # For NN, we'd need to re-evaluate to get exact metrics for JSON or pass them through. 
        # For now, let's just save the best_rmse.
        metrics = {"rmse": best_rmse}
    else:
        joblib.dump(best_model, "models/model.joblib")
        print(f"Best model saved to models/model.joblib (RMSE: {best_rmse})")
        
        # Re-evaluate to get all metrics for the best model to save to json
        predictions = best_model.predict(X_test)
        rmse, mae, r2 = eval_metrics(y_test, predictions)
        metrics = {"mae": mae, "rmse": rmse, "r2_score": r2}

    with open("metrics/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Metrics saved to metrics/metrics.json")

if __name__ == "__main__":
    main()
