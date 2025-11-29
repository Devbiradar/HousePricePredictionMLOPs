import streamlit as st
import requests
import json
import joblib
import pandas as pd
import os

st.set_page_config(page_title="House Price Prediction", layout="wide")

st.title("🏡 House Price Prediction App")
st.markdown("Enter the details of the house to predict its price (California Housing Dataset).")

# Sidebar for inputs
st.sidebar.header("Input Features")

def user_input_features():
    MedInc = st.sidebar.number_input("Median Income (MedInc)", min_value=0.0, value=3.5, step=0.1)
    HouseAge = st.sidebar.number_input("House Age (HouseAge)", min_value=0.0, value=25.0, step=1.0)
    AveRooms = st.sidebar.number_input("Average Rooms (AveRooms)", min_value=0.0, value=5.0, step=0.1)
    AveBedrms = st.sidebar.number_input("Average Bedrooms (AveBedrms)", min_value=0.0, value=1.0, step=0.1)
    Population = st.sidebar.number_input("Population", min_value=0.0, value=1000.0, step=10.0)
    AveOccup = st.sidebar.number_input("Average Occupancy (AveOccup)", min_value=0.0, value=3.0, step=0.1)
    Latitude = st.sidebar.number_input("Latitude", value=34.0, step=0.01)
    Longitude = st.sidebar.number_input("Longitude", value=-118.0, step=0.01)
    
    data = {
        "MedInc": MedInc,
        "HouseAge": HouseAge,
        "AveRooms": AveRooms,
        "AveBedrms": AveBedrms,
        "Population": Population,
        "AveOccup": AveOccup,
        "Latitude": Latitude,
        "Longitude": Longitude
    }
    return data

input_data = user_input_features()

# Display input data
st.subheader("User Input parameters")
st.write(input_data)

# Predict button
if st.button("Predict Price"):
    prediction = None
    
    # Option 1: Try calling FastAPI (if running locally)
    api_url = "http://localhost:8000/predict"
    try:
        response = requests.post(api_url, json=input_data, timeout=1) # Short timeout
        if response.status_code == 200:
            prediction = response.json()["predicted_price"]
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pass # API not available, proceed to fallback

    # Option 2: Load model directly (Fallback for Streamlit Cloud)
    if prediction is None:
        try:
            model_path = "models/model.joblib"
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                # Create DataFrame with correct column order
                cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
                df = pd.DataFrame([input_data])[cols]
                prediction = model.predict(df)[0]
            else:
                st.error("⚠️ Model file not found. Please ensure 'models/model.joblib' is in the repository.")
        except Exception as e:
            st.error(f"Error loading model: {e}")

    # Display Result
    if prediction is not None:
        st.success(f"Estimated House Price: ${prediction * 100000:,.2f}")
        if "response" not in locals(): # If we didn't get it from API
            st.caption("ℹ️ Prediction generated using local model (Serverless mode).")

st.markdown("---")
st.markdown("Built with Streamlit & FastAPI")
