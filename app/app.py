"""
Streamlit demo: pick a holdout test engine and compare the model's prediction with the official answer.

    streamlit run app/app.py
"""
import os
import sys

import pandas as pd
import streamlit as st

# Add src to the path so we can import the project's modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import numpy as np

from inference import health_status, load_deployed_predictor
from evaluate import evaluate_predictor, load_test_set
from train import load_config

# --- 1. UI Configuration ---
st.set_page_config(page_title="AI Predictive Maintenance", page_icon="✈️", layout="wide")


# --- 2. Cached loading (runs once per session) ---
@st.cache_resource
def load_predictor():
    config = load_config()
    # The deployed model (the ensemble when built), with the scaler saved at training time, like the API
    return load_deployed_predictor(config), config


@st.cache_data
def load_fleet(dataset, rul_cap):
    predictor, _ = load_predictor()
    fleet, official, _ = evaluate_predictor(predictor, dataset, rul_cap)
    test_df, _ = load_test_set(dataset)
    return fleet, official, test_df


# --- 3. Interactive Web App Layout ---
st.title("🛫 AI Engine Predictive Maintenance")

try:
    with st.spinner("Loading the model..."):
        predictor, config = load_predictor()
    model_name = {"cnn_lstm": "CNN-BiLSTM", "transformer": "Transformer"}.get(predictor.spec["model_type"], "LSTM")
    if hasattr(predictor, "describe"):
        d = predictor.describe()
        parts = f"{d['networks']} {model_name} networks" + (" and a gradient-boosting model" if d["gradient_boosting_weight"] > 0 else "")
        st.markdown(f"{parts} read the last {predictor.seq_len} cycles of an engine's sensor history and predict how many "
                    "flight cycles remain before failure, with a range calibrated on held-out engines.")
    else:
        st.markdown(f"The {model_name} network reads the last {predictor.seq_len} cycles of an engine's sensor history "
                    "and predicts how many flight cycles remain before failure.")
    st.divider()

    # --- Sidebar Controls ---
    st.sidebar.header("Engine selection")
    datasets = ["FD001", "FD002", "FD003", "FD004"]
    dataset = st.sidebar.selectbox("Test set:", datasets, index=datasets.index(config['data']['dataset_name']),
                                   help="FD001/FD003: one operating condition. FD002/FD004: six. FD003/FD004: two fault modes.")
    with st.spinner("Scoring the test engines..."):
        fleet, official, test_df = load_fleet(dataset, config['data']['rul_max_cap'])
    st.sidebar.markdown(f"Pick an engine from the NASA {dataset} holdout test set (never seen in training):")
    selected_engine = st.sidebar.selectbox("Engine Unit ID:", fleet['unit'].tolist())
    st.sidebar.divider()
    st.sidebar.caption(f"Test-set accuracy: RMSE {official['rmse']:.1f}, MAE {official['mae']:.1f} cycles")

    row = fleet[fleet['unit'] == selected_engine].iloc[0]
    predicted_rul = max(0, int(round(row['predicted_rul'])))
    actual_rul = int(row['true_rul'])
    error = predicted_rul - actual_rul

    # --- Render: Traffic Light System ---
    status = health_status(predicted_rul)
    if status == "healthy":
        st.success("🟢 **HEALTHY:** No maintenance needed soon.")
    elif status == "warning":
        st.warning("🟡 **WARNING:** Degradation detected. Schedule maintenance soon.")
    else:
        st.error("🔴 **CRITICAL:** Fewer than 30 cycles predicted. Ground the engine for overhaul.")

    # --- Render: KPI Big Numbers ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="🔮 Predicted cycles remaining", value=f"{predicted_rul}")
        if "rul_low" in row:
            level = int(predictor.interval_level * 100)
            st.caption(f"{level}% range: at least {max(0, round(row['rul_low']))} cycles" if not np.isfinite(row['rul_high'])
                       else f"{level}% range: {max(0, round(row['rul_low']))}–{round(row['rul_high'])} cycles")
    with col2:
        st.metric(label="🎯 True remaining cycles (official answer)", value=f"{actual_rul}")
    with col3:
        st.metric(label="⚖️ Prediction error", value=f"{error:+d}",
                  delta="predicted late (risky)" if error > 0 else "predicted early (safe side)" if error < 0 else "exact",
                  delta_color="inverse" if error > 0 else "normal" if error < 0 else "off")
    if row['n_cycles'] < predictor.seq_len:
        st.caption(f"This engine has only {row['n_cycles']} recorded cycles (the model reads {predictor.seq_len}); "
                   "the history is padded, so the prediction is less reliable.")

    st.divider()

    # --- Render: prediction over time ---
    unit_df = test_df[test_df['unit'] == selected_engine]
    trajectory = predictor.predict_trajectory(unit_df[predictor.features])
    n = len(unit_df)
    st.subheader("📉 Predicted vs true remaining life over the engine's history")
    st.line_chart(pd.DataFrame({
        "predicted RUL": trajectory.clip(min=0),
        "true RUL": [actual_rul + (n - 1 - i) for i in range(n)],
        f"true RUL capped at {config['data']['rul_max_cap']}": [min(actual_rul + (n - 1 - i), config['data']['rul_max_cap']) for i in range(n)],
    }, index=unit_df['cycles'].to_numpy()))

    # --- Render: sensors ---
    st.subheader("📊 Sensor telemetry as the model sees it (normalized, last 40 cycles)")
    plot_sensors = ['sensor_11', 'sensor_14', 'sensor_15']
    scaled = pd.DataFrame(predictor.scale(unit_df[predictor.features]), columns=predictor.input_names, index=unit_df['cycles'].to_numpy())
    st.line_chart(scaled[plot_sensors].tail(40))

except Exception as e:
    st.error(f"System Offline: {e}")
    st.info("Train a model first: `python src/train.py` creates models/best_model.pth and models/scaler.pkl.")
