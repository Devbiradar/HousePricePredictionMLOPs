import joblib
import pandas as pd
import os
import numpy as np

class ModelService:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        model_path = os.path.join("models", "model.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        self.model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")

    def predict(self, data: dict):
        if not self.model:
            self.load_model()
        
        # Convert dict to DataFrame (expecting single row)
        df = pd.DataFrame([data])
        
        # Ensure correct column order (same as training)
        # We might need to handle feature names if they differ, 
        # but assuming input dict keys match training features.
        # California housing features: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
        
        prediction = self.model.predict(df)
        return prediction[0]

model_service = ModelService()
