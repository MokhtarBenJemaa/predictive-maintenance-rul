import sys
import os
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import torch

# Add src to the path so we can import our custom neural network modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from preprocessing import load_cmapss_data
from models import CNNLSTMModel
from train import load_config

# --- 1. UI Configuration ---
st.set_page_config(page_title="AI Predictive Maintenance", page_icon="✈️", layout="wide")

# --- 2. Helper Functions (Cached so they run insanely fast) ---
@st.cache_resource
def load_ai_model():
    # Find the config file and load it
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config.yaml'))
    config = load_config(config_path)
    
    # Grab the important logic from config
    feature_cols = config['data']['features']
    seq_length = config['data']['sequence_length']
    
    # Inform PyTorch what CPU/GPU we have
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Construct the empty CNN-BiLSTM brain
    model = CNNLSTMModel(input_size=len(feature_cols), hidden_size=64, num_layers=2).to(device)
    
    # Load our winning weights securely from disc
    weights_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pth'))
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Lock the brain (Execution Mode)
    model.eval()
    
    return model, config, feature_cols, seq_length, device

@st.cache_data
def load_and_prep_data():
    # Grab the config so we know which files to grab
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config.yaml'))
    config = load_config(config_path)
    feature_cols = config['data']['features']
    
    # Construct file paths securely
    test_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', f"test_{config['data']['dataset_name']}.txt"))
    rul_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', f"RUL_{config['data']['dataset_name']}.txt"))
    scaler_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.pkl'))

    # Load raw text data
    test_df = load_cmapss_data(test_path)

    # Load actual RUL answers (for our secret comparison)
    true_rul_df = pd.read_csv(rul_path, header=None, names=['actual_rul'])

    # Use the exact scaler saved by train.py. Re-fitting a new one here (e.g. on train_FD001 only)
    # shifts the inputs away from what the model learned and wrecks the predictions.
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    return test_df, true_rul_df


# --- 3. Interactive Web App Layout ---
st.title("🛫 AI Engine Predictive Maintenance")
st.markdown("This dashboard feeds live sensor telemetry directly into a Convolutional Neural Network to instantly predict when an aircraft engine will catastrophically fail.")
st.divider()

try:
    with st.spinner("Waking up the CNN-BiLSTM Artificial Intelligence..."):
        model, config, feature_cols, seq_length, device = load_ai_model()
        test_df, true_rul_df = load_and_prep_data()

    # --- Sidebar Controls ---
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/e/e5/NASA_logo.svg", width=150)
    st.sidebar.header("Captain's Controls")
    st.sidebar.markdown("Pick a blind test engine from the NASA fleet:")
    
    engine_ids = test_df['unit'].unique()
    selected_engine = st.sidebar.selectbox("Engine Unit ID:", engine_ids)

    # --- Data Extraction & Math Logic ---
    unit_df = test_df[test_df['unit'] == selected_engine]
    features = unit_df[feature_cols].values
    
    # Run our strict edge-padding logic so the CNN doesn't crash on short flights
    if len(features) >= seq_length:
        last_sequence = features[-seq_length:]
    else:
        pad_size = seq_length - len(features)
        first_flight = features[0]
        pad = np.tile(first_flight, (pad_size, 1))
        last_sequence = np.vstack([pad, features])

    # --- Neural Network Prediction (Inference) ---
    X_tensor = torch.tensor(np.array([last_sequence]), dtype=torch.float32).to(device)
    with torch.no_grad():
        prediction = model(X_tensor).item()

    predicted_rul = max(0, int(round(prediction)))
    
    # Grab the true answer secretly so we can show how accurate the AI is
    actual_rul = int(true_rul_df.iloc[selected_engine - 1]['actual_rul'])
    margin_of_error = abs(predicted_rul - actual_rul)

    # --- Render: Traffic Light System ---
    if predicted_rul > 60:
        st.success("🟢 **HEALTHY:** This engine is performing optimally. Structural integrity is sound.")
    elif predicted_rul > 30:
        st.warning("🟡 **WARNING:** Engine is beginning to show degraded performance. Schedule maintenance soon.")
    else:
        st.error("🔴 **CRITICAL DANGER:** Catastrophic Failure Imminent. Ground this aircraft immediately for overhaul.")

    # --- Render: KPI Big Numbers ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="🔮 AI Predicted Flights Remaining", value=f"{predicted_rul}")
    with col2:
        st.metric(label="🎯 The Secret True Answer", value=f"{actual_rul}")
    with col3:
        st.metric(label="⚖️ AI Confidence Margin", value=f"± {margin_of_error}", delta=f"{margin_of_error} flights off", delta_color="inverse")

    st.divider()

    # --- Render: Visual Charts ---
    st.subheader("📊 Live Sensor Telemetry")
    st.markdown("These are the microscopic pressure and temperature vibrations that the Convolutional layers are actually hunting for.")
    
    # We will pick 3 known high-variance informative sensors for a beautiful aesthetic chart:
    plot_sensors = ['sensor_11', 'sensor_14', 'sensor_15']
    chart_data = unit_df[plot_sensors].tail(40)
    chart_data = chart_data.reset_index(drop=True)
    
    st.line_chart(chart_data)
    
    st.sidebar.divider()
    st.sidebar.caption("Powered by CNN-BiLSTM Deep Learning")

except Exception as e:
    st.error(f"System Offline: {e}")
    st.info("Are you sure you successfully ran the training script? We need the `.pth` file to be generated before the dashboard can load!")
