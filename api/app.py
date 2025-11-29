from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.inference import model_service
import uvicorn

app = FastAPI(title="House Price Prediction API", description="API for predicting house prices using California Housing dataset.")

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def read_root():
    return {"message": "Welcome to House Price Prediction API"}

@app.post("/predict")
def predict_price(features: HouseFeatures):
    try:
        data = features.dict()
        prediction = model_service.predict(data)
        return {"predicted_price": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
