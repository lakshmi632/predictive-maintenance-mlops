FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required by XGBoost/SHAP wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY artifacts/ ./artifacts/
COPY app/ ./app/
COPY dashboard/ ./dashboard/

EXPOSE 8000 8501