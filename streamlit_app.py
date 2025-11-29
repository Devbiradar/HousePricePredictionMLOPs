import streamlit as st
import requests
import json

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
    # Option 1: Call FastAPI endpoint (if running)
    # Option 2: Load model directly (for standalone demo)
    
    # Let's try calling the API first, if it fails, fallback or show error
    api_url = "http://localhost:8000/predict"
    
    try:
        response = requests.post(api_url, json=input_data)
        if response.status_code == 200:
            prediction = response.json()["predicted_price"]
            st.success(f"Estimated House Price: ${prediction * 100000:,.2f}") # Target is in 100k units
        else:
            st.error(f"Error from API: {response.text}")
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to FastAPI backend. Make sure it's running on port 8000.")
        st.info("Run: `uvicorn api.app:app --reload` in a terminal.")

st.markdown("---")
st.markdown("Built with Streamlit & FastAPI")
