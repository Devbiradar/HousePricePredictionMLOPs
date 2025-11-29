# House Price Prediction MLOps Project 🏠

This project implements a complete MLOps pipeline for predicting house prices using the California Housing dataset. It includes data versioning (DVC), experiment tracking (MLflow), model training (including PyTorch on AMD GPU), and deployment (FastAPI & Streamlit).

## 📂 Project Structure

```
house_price_mlops/
├── api/                # FastAPI application
├── data/               # Data (tracked by DVC)
├── eval_results/       # Evaluation metrics
├── metrics/            # Training metrics
├── models/             # Trained models
├── mlflow_runs/        # MLflow logs
├── src/                # Source code
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── utils.py
├── streamlit_app.py    # Streamlit UI
├── dvc.yaml            # DVC pipeline definition
├── Dockerfile          # Container configuration
└── requirements.txt    # Python dependencies
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Git
- DVC

### Installation

1. **Clone the repository:**

    ```bash
    git clone <repo_url>
    cd house_price_mlops
    ```

2. **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

### 🔄 Reproduce Pipeline (DVC)

To run the entire pipeline (Data Prep -> Train -> Evaluate):

```bash
dvc repro
```

This will:

1. Download and split data (`data/processed/`).
2. Train models (Linear Regression, Random Forest, XGBoost, PyTorch).
3. Log experiments to MLflow.
4. Save the best model to `models/model.joblib`.
5. Evaluate the model and save metrics to `eval_results/metrics.json`.

### 📊 Experiment Tracking (MLflow)

View experiment logs and model comparison:

```bash
mlflow ui
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

### 🔌 API Deployment (FastAPI)

Start the API server:

```bash
uvicorn api.app:app --reload
```

- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Predict Endpoint**: `POST /predict`

### 🖥️ User Interface (Streamlit)

Run the interactive web app:

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 🐳 Docker

Build and run the container:

```bash
docker build -t house-price-mlops .
docker run -p 8000:8000 house-price-mlops
```

## 🧠 Models

The pipeline trains multiple models and selects the best one based on RMSE:

- **Linear Regression**
- **Random Forest**
- **XGBoost**
- **PyTorch Neural Network** (Optimized for AMD GPU via `torch-directml`)

## 📈 Metrics

Evaluation metrics (RMSE, MAE, R2) are tracked in `eval_results/metrics.json` and MLflow.
