import os
import math
import random
import requests
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
LOG_PATH = "artifacts/production_logs.csv"

st.set_page_config(
    page_title="FactoryGuard AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean styling for cards and readability
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 14px 18px;
        border-radius: 10px;
    }
    .action-box {
        padding: 14px 18px;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        background-color: rgba(59, 130, 246, 0.08);
        margin-top: 10px;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_maintenance_recommendation(risk_level: str, top_driver: str, temp_diff: float, power_kw: float, tool_wear: int) -> str:
    if risk_level == "LOW":
        return "No intervention needed. Continue standard scheduled monitoring."
    actions = []
    if "Tool wear" in top_driver or tool_wear >= 200:
        actions.append("Replace or re-index the cutting tool insert (wear approaching end-of-life).")
    if "Torque" in top_driver or power_kw > 9.0:
        actions.append("Reduce spindle feed rate or depth of cut to relieve mechanical overstrain.")
    if "temperature" in top_driver.lower() or temp_diff < 8.6:
        actions.append("Check coolant flow and enclosure ventilation (narrow thermal dissipation margin).")
    if not actions:
        actions.append("Schedule a preventive mechanical and thermal inspection before the next shift.")
    return " ".join(actions)


# --- SIDEBAR: LIVE STATUS & QUICK HELP ---
with st.sidebar:
    st.header("System Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("Inference Engine: Online")
        st.metric("Model Architecture", health.get("model", "XGBoost"))
        st.metric("Alert Cutoff Threshold", f"{health.get('threshold', 0.5) * 100:.1f}%")
        st.metric("Logged Predictions", health.get("logged_samples", 0))
    except requests.exceptions.RequestException:
        st.error("API Offline — start Uvicorn on port 8000")

    st.divider()
    with st.expander("Sensor Reference Guide", expanded=False):
        st.markdown(
            """
            * **Product Variant (L / M / H):** Material quality grade; `L` (Low) variants experience higher wear rates.
            * **Air & Process Temp (K):** Ambient vs. spindle temperature. A difference below **8.6 K** signals poor heat dissipation.
            * **Rotational Speed (rpm):** Spindle speed (normal: ~1,300–1,800 rpm).
            * **Torque (Nm):** Rotational load (normal: ~30–50 Nm).
            * **Tool Wear (min):** Cumulative cutting time; failure risk climbs sharply past **200 min**.
            """
        )

    st.divider()
    if st.button("Clear Logs & Reset Monitor", use_container_width=True):
        try:
            requests.delete(f"{API_URL}/reset-logs", timeout=5)
            st.toast("Production logs and drift report cleared!", icon="🧹")
            st.rerun()
        except requests.exceptions.RequestException as e:
            st.error(f"Reset failed: {e}")

# --- HEADER ---
st.title("FactoryGuard AI: Predictive Maintenance & Drift Monitor")
st.caption("Interactive machine health diagnostics, plain-English root cause explanations, and automated sensor drift tracking.")

tab1, tab2, tab3 = st.tabs([
    "1. Machine Health Diagnostics",
    "2. Live Logs & Drift Monitor",
    "3. How It Works (Model Card)",
])

# =========================================================
# TAB 1: INTERACTIVE DIAGNOSTICS & PLAIN-ENGLISH INSIGHTS
# =========================================================
with tab1:
    st.markdown("#### Step 1: Choose a Preset Scenario or Customize Sensors")

    defaults = {
        "product_type": "M",
        "air_temp": 299.5,
        "process_temp": 309.8,
        "rotational_speed": 1550,
        "torque": 38.0,
        "tool_wear": 65,
        "auto_run": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("Healthy Baseline", use_container_width=True, help="Normal mid-shift CNC operation"):
        st.session_state.update(
            product_type="M", air_temp=299.5, process_temp=309.8, rotational_speed=1550, torque=38.0, tool_wear=65, auto_run=True
        )
    if p2.button("Overheating Warning", use_container_width=True, help="High ambient heat with narrow cooling margin"):
        st.session_state.update(
            product_type="L", air_temp=304.2, process_temp=312.4, rotational_speed=1340, torque=52.0, tool_wear=140, auto_run=True
        )
    if p3.button("Critical Tool Wear", use_container_width=True, help="High torque combined with worn cutting tool"):
        st.session_state.update(
            product_type="L", air_temp=301.0, process_temp=310.8, rotational_speed=1280, torque=64.5, tool_wear=225, auto_run=True
        )
    if p4.button("High-Speed Power Surge", use_container_width=True, help="Extreme spindle RPM causing power stress"):
        st.session_state.update(
            product_type="H", air_temp=300.5, process_temp=310.5, rotational_speed=2650, torque=36.0, tool_wear=110, auto_run=True
        )

    st.divider()
    left_col, right_col = st.columns([1.1, 1], gap="large")

    with left_col:
        st.markdown("#### Step 2: Adjust Machine Sensor Readings")
        c1, c2 = st.columns(2)
        with c1:
            product_type = st.selectbox(
                "Product Quality Variant",
                options=["L", "M", "H"],
                index=["L", "M", "H"].index(st.session_state.product_type),
                help="L = Low grade, M = Medium grade, H = High grade",
            )
            air_temp = st.slider("Air Temperature (K)", 295.0, 305.0, float(st.session_state.air_temp), 0.1)
            process_temp = st.slider("Process Temperature (K)", 305.0, 315.0, float(st.session_state.process_temp), 0.1)

        with c2:
            rotational_speed = st.slider("Rotational Speed (rpm)", 1100, 2900, int(st.session_state.rotational_speed), 10)
            torque = st.slider("Torque (Nm)", 3.0, 80.0, float(st.session_state.torque), 0.5)
            tool_wear = st.slider("Tool Wear (min)", 0, 260, int(st.session_state.tool_wear), 1)

        # Calculated physical indicators
        temp_diff = round(process_temp - air_temp, 2)
        mech_power_kw = round((torque * rotational_speed * 2 * math.pi / 60) / 1000, 2)

        st.markdown("##### Computed Operating Indicators")
        d1, d2 = st.columns(2)
        d1.metric(
            "Cooling Margin (Process - Air)",
            f"{temp_diff} K",
            delta="Low Margin (<8.6 K)" if temp_diff < 8.6 else "Normal Margin",
            delta_color="inverse" if temp_diff < 8.6 else "normal",
        )
        d2.metric(
            "Spindle Power Output",
            f"{mech_power_kw} kW",
            delta="Out of Band" if (mech_power_kw < 3.5 or mech_power_kw > 9.0) else "Optimal (3.5–9 kW)",
            delta_color="inverse" if (mech_power_kw < 3.5 or mech_power_kw > 9.0) else "normal",
        )

        run_btn = st.button("Diagnose Machine Health", type="primary", use_container_width=True)

    with right_col:
        st.markdown("#### Step 3: Diagnostic Results & Action Plan")
        if run_btn or st.session_state.auto_run:
            st.session_state.auto_run = False
            payload = {
                "product_type": product_type,
                "air_temperature": air_temp,
                "process_temperature": process_temp,
                "rotational_speed": rotational_speed,
                "torque": torque,
                "tool_wear": tool_wear,
            }
            try:
                pred_res = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
                pred_res.raise_for_status()
                data = pred_res.json()

                exp_res = requests.post(f"{API_URL}/explain", json=payload, timeout=5)
                exp_res.raise_for_status()
                contributions = exp_res.json()["contributions"]

                m1, m2, m3 = st.columns(3)
                m1.metric("Failure Probability", f"{data['failure_probability'] * 100:.1f}%")
                m2.metric("Alert Threshold", f"{data['threshold_used'] * 100:.1f}%")
                m3.metric("Risk Level", data["risk_level"])

                # Identify top positive risk contributor
                sorted_drivers = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
                top_driver, top_val = sorted_drivers[0]
                recommendation = get_maintenance_recommendation(
                    data["risk_level"], top_driver, temp_diff, mech_power_kw, tool_wear
                )

                if data["risk_level"] == "HIGH":
                    st.error(f"**High Failure Risk Detected** — Primary factor: **{top_driver}**.")
                elif data["risk_level"] == "MODERATE":
                    st.warning(f"**Moderate Risk Warning** — Elevated reading on **{top_driver}**.")
                else:
                    st.success("**Machine Healthy** — Operating safely well below the failure threshold.")

                st.markdown(
                    f'<div class="action-box"><strong>Recommended Action:</strong> {recommendation}</div>',
                    unsafe_allow_html=True,
                )

                # SHAP Horizontal Bar Chart
                shap_df = pd.DataFrame(
                    [{"Sensor / Feature": k, "Impact Score": v} for k, v in contributions.items()]
                ).sort_values("Impact Score", key=abs, ascending=True)

                shap_df["Effect"] = shap_df["Impact Score"].apply(
                    lambda x: "Pushes Toward Failure" if x > 0 else "Keeps Machine Safe"
                )

                fig = px.bar(
                    shap_df,
                    x="Impact Score",
                    y="Sensor / Feature",
                    color="Effect",
                    orientation="h",
                    color_discrete_map={
                        "Pushes Toward Failure": "#ef4444",
                        "Keeps Machine Safe": "#22c55e",
                    },
                    title="Sensor Influence Breakdown (SHAP Values)",
                )
                fig.update_layout(height=310, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to FastAPI backend: {e}")

# =========================================================
# TAB 2: LIVE TELEMETRY LOGS & EVIDENTLY DRIFT MONITOR
# =========================================================
with tab2:
    st.markdown("#### Live Production Telemetry Log")
    if os.path.exists(LOG_PATH):
        logs_df = pd.read_csv(LOG_PATH)
        c_info, c_dl = st.columns([3, 1])
        c_info.caption(f"Showing the most recent {min(len(logs_df), 15)} of {len(logs_df)} recorded inference requests.")
        c_dl.download_button(
            "Download Logs (CSV)",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="production_telemetry_logs.csv",
            mime="text/csv",
            use_container_width=True,
        )
        display_df = logs_df.tail(15).iloc[::-1].copy()
        display_df["Failure Risk (%)"] = (display_df["prediction_prob"] * 100).round(2)
        cols_to_show = [
            "Air temperature",
            "Process temperature",
            "Rotational speed",
            "Torque",
            "Tool wear",
            "Failure Risk (%)",
        ]
        st.dataframe(display_df[cols_to_show], use_container_width=True, hide_index=True)
    else:
        st.info("No telemetry logged yet. Run a diagnosis in Tab 1 or simulate a shift batch below.")

    st.divider()
    st.markdown("#### Sensor Data Drift Simulator & Evidently AI Report")
    st.write(
        "Simulate incoming shift data to test whether production sensor distributions have drifted away from the "
        "training baseline (requiring model retraining)."
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button("Simulate 40 Normal Shift Readings", use_container_width=True):
            with st.spinner("Sending normal telemetry..."):
                for _ in range(40):
                    payload = {
                        "product_type": random.choice(["L", "L", "M", "H"]),
                        "air_temperature": round(random.gauss(300.0, 1.8), 2),
                        "process_temperature": round(random.gauss(310.0, 1.4), 2),
                        "rotational_speed": int(random.gauss(1538, 170)),
                        "torque": round(max(5.0, random.gauss(40.0, 9.5)), 2),
                        "tool_wear": random.randint(10, 200),
                    }
                    requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            st.toast("40 normal readings logged!", icon="✅")
            st.rerun()

    with s2:
        if st.button("Simulate 40 Degraded Shift Readings", use_container_width=True):
            with st.spinner("Sending degraded/drifted telemetry..."):
                for _ in range(40):
                    payload = {
                        "product_type": "L",
                        "air_temperature": round(random.gauss(304.2, 0.8), 2),
                        "process_temperature": round(random.gauss(313.5, 0.7), 2),
                        "rotational_speed": int(random.gauss(1320, 90)),
                        "torque": round(random.gauss(58.0, 6.0), 2),
                        "tool_wear": random.randint(200, 250),
                    }
                    requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            st.toast("40 drifted readings logged!", icon="⚠️")
            st.rerun()

    with s3:
        eval_clicked = st.button("Run Drift Analysis Report", type="primary", use_container_width=True)

    if eval_clicked:
        try:
            drift_res = requests.get(f"{API_URL}/drift-status", timeout=15).json()
            if drift_res.get("status") != "evaluated":
                st.warning(drift_res.get("message", "Log at least 30 readings first."))
            else:
                if drift_res["drift_detected"]:
                    st.error(
                        f"**DATA DRIFT DETECTED** across {drift_res['samples_analyzed']} logged samples. "
                        "Sensor operating conditions have shifted significantly—retraining is recommended."
                    )
                else:
                    st.success(
                        f"**NO SIGNIFICANT DRIFT** across {drift_res['samples_analyzed']} logged samples. "
                        "Incoming sensor distributions match training data."
                    )

                html_res = requests.get(f"{API_URL}/drift-report", timeout=15)
                if html_res.status_code == 200:
                    components.html(html_res.text, height=900, scrolling=True)
        except requests.exceptions.RequestException as e:
            st.error(f"Drift evaluation error: {e}")

# =========================================================
# TAB 3: PROJECT & MODEL OVERVIEW FOR USERS / RECRUITERS
# =========================================================
with tab3:
    st.markdown("### System Architecture & Engineering Highlights")
    st.write(
        "FactoryGuard AI is an end-to-end machine learning system designed to predict industrial equipment failures "
        "on severely imbalanced telemetry data (~3.39% failure rate) while continuously monitoring incoming data quality."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **1. Handling Severe Class Imbalance**
            * Trained on the **UCI AI4I 2020 Predictive Maintenance Dataset** (10,000 samples).
            * Evaluated using **PR-AUC** and **F1-Score** rather than raw accuracy (which is misleading on 96.6% healthy data).
            * Applied cost-sensitive learning (`scale_pos_weight`) and **Precision-Recall threshold tuning** to minimize missed failures.
            """
        )
    with col_b:
        st.markdown(
            """
            **2. Production MLOps & Explainability**
            * **FastAPI + Pydantic:** Strict schema validation on incoming sensor payloads with `/predict`, `/explain`, and `/drift-status` endpoints.
            * **SHAP TreeExplainer:** Computes real-time feature attributions for every single prediction.
            * **Evidently AI:** Compares live logged sensor distributions against training reference baselines to flag covariate shift.
            """
        )