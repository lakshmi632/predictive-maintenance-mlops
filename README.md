
# FactoryGuard AI: Predictive Maintenance & Drift Monitoring System

An end-to-end machine learning and MLOps pipeline that predicts industrial CNC milling machine failures on severely imbalanced telemetry data (~3.39% failure rate), provides real-time **SHAP** root-cause explanations, and monitors incoming production sensor data for covariate shift using **Evidently AI**.

## System Architecture


    UCI AI4I 2020 Dataset ──▶ Training Pipeline (train.py)
                              ├── XGBoost Classifier (Cost-Sensitive)
                              ├── Precision-Recall Threshold Tuning  
                              └── Exports: model.json, metadata.json, reference_data.parquet
                                        │
                                        ▼
                                        
    Streamlit UI (Port 8501) ◀──▶ FastAPI Service (Port 8000)
      ├── Live Diagnostics          ├── POST /predict (Pydantic validation + CSV logging)     
      ├── SHAP Feature Impact       ├── POST /explain (TreeExplainer attributions)    
      └── Drift Simulator           └── GET  /drift-status & /drift-report (Evidently AI)

## Key Features
Imbalanced Classification & Threshold Optimization: Addresses the 96.6% vs. 3.4% class skew using cost-sensitive gradient boosting (scale_pos_weight) and Precision-Recall curve threshold tuning rather than optimizing for misleading raw accuracy.

Real-Time Explainability (SHAP): Every prediction returns per-sensor SHAP feature attributions alongside automated maintenance recommendations.

Automated Data Drift Detection (Evidently AI): Logs incoming inference telemetry and evaluates statistical distribution shifts against the training reference baseline (reference_data.parquet) to alert engineers when retraining is needed.

Production-Ready Deployment: Decoupled FastAPI backend and Streamlit frontend containerized with Docker and Docker Compose.

## Project Structure

    predictive-maintenance-mlops/
    ├── app/    
    │   ├── __init__.py    
    │   ├── main.py              # FastAPI endpoints (/predict, /explain, /drift-status)    
    │   ├── schemas.py           # Pydantic v2 telemetry validation schemas   
    │   └── drift_monitor.py     # Evidently AI drift evaluation logic
    ├── artifacts/
    │   ├── xgb_maintenance_model.json
    │   ├── model_metadata.json
    │   └── reference_data.parquet
    ├── dashboard/
    │   └── streamlit_app.py     # Interactive diagnostics, SHAP charts & drift UI
    ├── notebooks/
    │   └── Predictive_Maintenance_System.ipynb
    ├── train.py                 # Reproducible model training & artifact export script
    ├── requirements.txt
    ├── Dockerfile
    └── docker-compose.yml
## Application Preview

### Real-Time Failure Diagnostics & SHAP Root-Cause Analysis
![Machine Health Diagnostics & SHAP Chart](assets/diagnostics_shap.png)

### Automated Sensor Data Drift Detection (Evidently AI)
![Evidently AI Data Drift Monitor](assets/drift_report.png)

## Quickstart
### Option 1: Local Virtual Environment
Bash
# 1. Clone the repository
    git clone [https://github.com/](https://github.com/)lakshmi632/predictive-maintenance-mlops.git
    cd predictive-maintenance-mlops

# 2. Create and activate a virtual environment
    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
    pip install -r requirements.txt

# 4. (Optional) Retrain model and regenerate artifacts
    python train.py

# 5. Start FastAPI backend (Terminal 1)
    uvicorn app.main:app --reload --port 8000

# 6. Start Streamlit dashboard (Terminal 2)
    streamlit run dashboard/streamlit_app.py --server.port 8501
    Open http://127.0.0.1:8501 for the dashboard or http://127.0.0.1:8000/docs for the Swagger API documentation.

### Option 2: Docker Compose
Bash
    
    docker compose up --build

Dataset Attribution & Disclaimer
Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (licensed under CC BY 4.0).

Note: Because the AI4I 2020 dataset consists of synthetic industrial telemetry, model metrics reflect benchmark performance on simulated operating conditions rather than validated live factory deployment.

## Group Members

**1. Lakshmi Priya P V**

**2. Malavika**

**3. Shreya Sudheer U**

Computer Science and Engineering

APJ Abdul Kalam Technological University (KTU)

MES College of Engineering

**Areas of Interest:**

- Artificial Intelligence
- Machine Learning
- Data Science
- Python Development
- Natural Language Processing

**Connect With Me**

- LinkedIn: https://www.linkedin.com/in/lakshmi-priya-p-v-a37423360/
- GitHub: https://github.com/lakshmi632

---

