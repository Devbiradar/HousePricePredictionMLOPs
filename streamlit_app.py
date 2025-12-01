import streamlit as st
import requests
import json
import joblib
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    layout="wide",
    page_icon="🏡",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom CSS (Glassmorphism & Modern UI)
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        font-family: 'Inter', sans-serif;
        color: #1f2937;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.5);
    }

    /* Headings */
    h1, h2, h3 {
        color: #111827;
        font-weight: 700;
    }
    h1 {
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    /* Cards / Containers */
    .css-1r6slb0, .stDataFrame, .stPlotlyChart {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.6);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
    }

    /* Metrics */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.6);
        backdrop-filter: blur(8px);
        border-radius: 12px;
        padding: 15px;
        border: 1px solid rgba(255, 255, 255, 0.4);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 15px rgba(0, 0, 0, 0.1);
    }
    div[data-testid="stMetricLabel"] {
        color: #6b7280;
        font-size: 0.9rem;
    }
    div[data-testid="stMetricValue"] {
        color: #1f2937;
        font-weight: 700;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #4f46e5 0%, #3b82f6 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4);
        width: 100%;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #4338ca 0%, #2563eb 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.6);
    }
    div.stButton > button:active {
        transform: translateY(0);
    }

    /* Custom Classes */
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 25px rgba(118, 75, 162, 0.4);
        margin-top: 2rem;
    }
    .prediction-title {
        font-size: 1.2rem;
        opacity: 0.9;
        margin-bottom: 0.5rem;
    }
    .prediction-value {
        font-size: 3.5rem;
        font-weight: 800;
        margin: 0;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title("🏡 House Price Prediction")
st.markdown("<p style='text-align: center; color: #4b5563; margin-bottom: 40px; font-size: 1.1rem;'>Advanced MLOps Pipeline with California Housing Dataset</p>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar & Inputs
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("Adjust the parameters below to estimate the house price.")

def user_input_features():
    st.sidebar.markdown("### Input Parameters")
    MedInc = st.sidebar.number_input("Median Income ($10k)", min_value=0.0, value=3.5, step=0.1, help="Median income in block group")
    HouseAge = st.sidebar.number_input("House Age (Years)", min_value=0.0, value=25.0, step=1.0)
    AveRooms = st.sidebar.number_input("Average Rooms", min_value=0.0, value=5.0, step=0.1)
    AveBedrms = st.sidebar.number_input("Average Bedrooms", min_value=0.0, value=1.0, step=0.1)
    Population = st.sidebar.number_input("Population", min_value=0.0, value=1000.0, step=10.0)
    AveOccup = st.sidebar.number_input("Average Occupancy", min_value=0.0, value=3.0, step=0.1)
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
input_df = pd.DataFrame([input_data])

# -----------------------------------------------------------------------------
# Main Content Area
# -----------------------------------------------------------------------------
col_left, col_right = st.columns([1, 1.5], gap="large")

with col_left:
    st.markdown("### 📊 Input Summary")
    
    # Radar Chart for normalized features (just for visualization)
    # We normalize roughly based on typical ranges for the chart
    categories = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'AveOccup']
    # Approximate max values for normalization
    max_values = {'MedInc': 15, 'HouseAge': 52, 'AveRooms': 10, 'AveBedrms': 5, 'AveOccup': 6}
    
    values = [min(input_data[cat] / max_values[cat], 1.0) for cat in categories]
    values += values[:1] # Close the loop
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(4, 4), subplot_kw=dict(polar=True))
    ax.fill(angles, values, color='#4f46e5', alpha=0.25)
    ax.plot(angles, values, color='#4f46e5', linewidth=2)
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9, color='#4b5563')
    ax.spines['polar'].set_visible(False)
    ax.grid(color='#e5e7eb')
    fig.patch.set_alpha(0.0) # Transparent background
    st.pyplot(fig)

    st.info("Adjust the sliders in the sidebar to change these values.")

with col_right:
    st.markdown("### 📝 Key Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Median Income", f"${input_data['MedInc']*10}k")
    m2.metric("House Age", f"{int(input_data['HouseAge'])} yrs")
    m3.metric("Population", f"{int(input_data['Population'])}")
    
    m4, m5, m6 = st.columns(3)
    m4.metric("Avg Rooms", f"{input_data['AveRooms']:.1f}")
    m5.metric("Avg Bedrooms", f"{input_data['AveBedrms']:.1f}")
    m6.metric("Occupancy", f"{input_data['AveOccup']:.1f}")

    # -------------------------------------------------------------------------
    # Prediction Logic
    # -------------------------------------------------------------------------
    st.markdown("---")
    if st.button("✨ Predict Price", use_container_width=True):
        prediction = None
        
        # Option 1: API
        api_url = "http://localhost:8000/predict"
        try:
            with st.spinner("Contacting API..."):
                response = requests.post(api_url, json=input_data, timeout=1)
                if response.status_code == 200:
                    prediction = response.json()["predicted_price"]
        except:
            pass

        # Option 2: Local Model
        if prediction is None:
            try:
                model_path = "models/model.joblib"
                if os.path.exists(model_path):
                    model = joblib.load(model_path)
                    cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
                    df = pd.DataFrame([input_data])[cols]
                    prediction = model.predict(df)[0]
            except Exception as e:
                st.error(f"Error: {e}")

        # Display Result
        if prediction is not None:
            price_formatted = f"${prediction * 100000:,.2f}"
            st.markdown(f"""
                <div class="prediction-card">
                    <div class="prediction-title">Estimated Property Value</div>
                    <div class="prediction-value">{price_formatted}</div>
                </div>
            """, unsafe_allow_html=True)
            if "response" not in locals():
                st.caption("⚡ Serverless Inference (Local Model)")

