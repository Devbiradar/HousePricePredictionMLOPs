FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000
EXPOSE 8501

# Default command (can be overridden)
# For example, to run API: uvicorn api.app:app --host 0.0.0.0 --port 8000
# To run Streamlit: streamlit run streamlit_app.py
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
