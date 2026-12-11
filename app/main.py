import json
import os
import csv
import shap
import pandas as pd
from xgboost import XGBClassifier
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

from app.schemas import SensorReading, PredictionResponse
from app.drift_monitor import evaluate_drift, LOG_PATH, REPORT_HTML_PATH

app = FastAPI(
    title="FactoryGuard AI — Predictive Maintenance & Drift Monitoring API",
    version="1.2.0",
    description="Real-time machine failure inference with SHAP explanations and Evidently AI drift monitoring.",
)

# Load model artifacts at startup
MODEL_PATH = "artifacts/xgb_maintenance_model.json"
META_PATH = "artifacts/model_metadata.json"

model = XGBClassifier()
model.load_model(MODEL_PATH)
explainer = shap.TreeExplainer(model)

with open(META_PATH, "r") as f:
    metadata = json.load(f)

FEATURE_ORDER = metadata["features"]
THRESHOLD = metadata["threshold"]


def encode_input(reading: SensorReading) -> dict:
    return {
        "Air temperature": reading.air_temperature,
        "Process temperature": reading.process_temperature,
        "Rotational speed": reading.rotational_speed,
        "Torque": reading.torque,
        "Tool wear": reading.tool_wear,
        "Type_H": 1 if reading.product_type == "H" else 0,
        "Type_L": 1 if reading.product_type == "L" else 0,
        "Type_M": 1 if reading.product_type == "M" else 0,
    }


def log_prediction(row: dict):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    logged_count = 0
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r") as f:
            logged_count = max(0, sum(1 for _ in f) - 1)
    return {
        "status": "healthy",
        "model": metadata["model_name"],
        "threshold": THRESHOLD,
        "logged_samples": logged_count,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_failure(reading: SensorReading):
    encoded = encode_input(reading)
    df_input = pd.DataFrame([encoded])[FEATURE_ORDER]

    prob = float(model.predict_proba(df_input)[0, 1])
    is_failure = prob >= THRESHOLD

    if prob >= THRESHOLD:
        risk = "HIGH"
    elif prob >= THRESHOLD * 0.6:
        risk = "MODERATE"
    else:
        risk = "LOW"

    log_row = {**encoded, "prediction_prob": prob}
    log_prediction(log_row)

    return PredictionResponse(
        failure_probability=round(prob, 4),
        failure_predicted=is_failure,
        threshold_used=round(THRESHOLD, 4),
        risk_level=risk,
    )


@app.post("/explain")
def explain_prediction(reading: SensorReading):
    encoded = encode_input(reading)
    df_input = pd.DataFrame([encoded])[FEATURE_ORDER]
    shap_vals = explainer.shap_values(df_input)[0]

    contributions = {
        feature: round(float(val), 4)
        for feature, val in zip(FEATURE_ORDER, shap_vals)
        if not feature.startswith("Type_")
    }
    contributions["Product Variant (Type)"] = round(
        float(sum(shap_vals[i] for i, f in enumerate(FEATURE_ORDER) if f.startswith("Type_"))), 4
    )
    return {"contributions": contributions}


@app.get("/drift-status")
def get_drift_status():
    return evaluate_drift(min_samples=30)


@app.get("/drift-report", response_class=HTMLResponse)
def view_drift_report():
    if not os.path.exists(REPORT_HTML_PATH):
        raise HTTPException(status_code=404, detail="Drift report not generated yet. Call /drift-status first.")
    with open(REPORT_HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.delete("/reset-logs")
def reset_logs():
    for path in [LOG_PATH, REPORT_HTML_PATH]:
        if os.path.exists(path):
            os.remove(path)
    return {"status": "reset", "message": "Production logs and drift report cleared."}

from fastapi.responses import HTMLResponse, RedirectResponse
