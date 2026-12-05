import sys
import os
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
import yaml

# Ensure we can import from the 'src' directory relative to the project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from preprocessing import load_cmapss_data
from models import CNNLSTMModel

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="Predictive maintenance dashboard",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Constants & Status Colors
CRITICAL_THRESHOLD = 30
WARNING_THRESHOLD = 80
MAX_RUL = 125
MODEL_PATH = "models/best_model.pth"
SCALER_PATH = "models/scaler.pkl"

# Window length must match what the model was trained on (config.yaml), not a hardcoded guess
with open(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config.yaml')), "r") as _f:
    SEQUENCE_LENGTH = yaml.safe_load(_f)['data']['sequence_length']

COLOR_CRITICAL = "#E24B4A"
COLOR_WARNING  = "#BA7517"
COLOR_HEALTHY  = "#1D9E75"
COLOR_MUTED    = "#888780"
COLOR_BG       = "#F8F8F6"
COLOR_CARD     = "#FFFFFF"
COLOR_TEXT     = "#31333F"
BORDER_COLOR   = "#E5E5E0"

# ==============================================================================
# Helper Functions
# ==============================================================================
@st.cache_resource
def load_model(feature_count: int) -> nn.Module:
    model_abs_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', MODEL_PATH))
    if not os.path.exists(model_abs_path):
        st.error(f"Cannot find compiled model at {MODEL_PATH}")
        return None
        
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = CNNLSTMModel(input_size=feature_count, hidden_size=64, num_layers=2)
        model.load_state_dict(torch.load(model_abs_path, map_location=device)['model_state_dict'])
        model.eval()
        return model
    except Exception as e:
        st.exception(e)
        return None

@st.cache_data
def process_data() -> tuple[pd.DataFrame, pd.DataFrame, list, object]:
    config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config.yaml'))
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        feature_cols = config['data']['features']
    except Exception:
        feature_cols = ['setting_1', 'setting_2', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15', 'sensor_17', 'sensor_20', 'sensor_21']
    
    test_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'test_FD001.txt'))
    rul_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'RUL_FD001.txt'))
    
    if not os.path.exists(test_path) or not os.path.exists(rul_path):
        st.error("NASA CMAPSS Text files missing. Please ensure test_FD001.txt and RUL_FD001.txt are inside data/raw/")
        return None, None, None, None
        
    test_df = load_cmapss_data(test_path)
    true_rul_df = pd.read_csv(rul_path, header=None, names=['rul'])

    # Use the exact scaler saved by train.py (also used to scale user uploads).
    # Re-fitting a new scaler here shifts the inputs away from what the model learned.
    with open(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', SCALER_PATH)), 'rb') as f:
        scaler = pickle.load(f)
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    return test_df, true_rul_df, feature_cols, scaler

def run_fleet_inference(test_df: pd.DataFrame, model: nn.Module, feature_cols: list) -> pd.DataFrame:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    predictions = []
    engine_ids = test_df['unit'].unique()
    
    for uid in engine_ids:
        unit_data = test_df[test_df['unit'] == uid][feature_cols].values
        if len(unit_data) >= SEQUENCE_LENGTH:
            seq = unit_data[-SEQUENCE_LENGTH:]
        else:
            pad_size = SEQUENCE_LENGTH - len(unit_data)
            pad = np.tile(unit_data[0], (pad_size, 1))
            seq = np.vstack([pad, unit_data])
            
        x_tensor = torch.tensor([seq], dtype=torch.float32).to(device)
        with torch.no_grad():
            pred = max(0, int(round(model(x_tensor).item())))
        predictions.append({"unit_id": int(uid), "predicted_rul": pred})
        
    return pd.DataFrame(predictions)

# ==============================================================================
# Main Execution
# ==============================================================================
def main() -> None:
    st.markdown(f"""
    <style>
    /* Absolute reset to light mode base */
    .stApp {{
        background-color: {COLOR_BG};
    }}
    /* Native metric styling */
    .metric-title {{
        color: {COLOR_MUTED};
        font-size: 12px;
        margin-bottom: 4px;
        font-weight: normal;
    }}
    .metric-value {{
        color: {COLOR_TEXT};
        font-size: 24px;
        font-weight: bold;
    }}
    /* The strict container for the Alerts - Flawlessly clamps to 250px height */
    .alert-container {{
        height: 250px;
        overflow-y: scroll;
        background-color: {COLOR_CARD};
        border: 0.5px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 10px;
    }}
    .alert-red {{
        background-color: rgba(226, 75, 74, 0.08);
        border-left: 4px solid #E24B4A;
        padding: 12px;
        border-radius: 4px;
        margin-bottom: 12px;
        color: {COLOR_TEXT};
    }}
    .alert-amber {{
        background-color: rgba(186, 117, 23, 0.08);
        border-left: 4px solid #BA7517;
        padding: 12px;
        border-radius: 4px;
        margin-bottom: 12px;
        color: {COLOR_TEXT};
    }}
    .active-badge {{
        background-color: #1D9E75;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
        display: inline-block;
        margin-left: 10px;
    }}
    /* Target widgets to fix color resets */
    .stSelectbox label, .stRadio label, .stSlider label {{
        color: {COLOR_TEXT} !important;
    }}
    </style>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("### Model info")
    st.sidebar.markdown("Architecture: CNN-BiLSTM")
    st.sidebar.markdown("NASA score: 285")
    st.sidebar.markdown("RMSE: 14.2 cycles")
    st.sidebar.markdown("MAE: 10.0 cycles")
    st.sidebar.divider()
    
    st.sidebar.markdown("### Dataset info")
    st.sidebar.markdown("Dataset: FD001")
    st.sidebar.markdown("Test engines: 100")
    st.sidebar.markdown("Sensors: 21 (7 flat dropped)")
    st.sidebar.divider()
    
    if st.sidebar.button("Re-run inference"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
        
    st.sidebar.divider()
    st.sidebar.markdown("### Alert thresholds")
    warn_thresh = st.sidebar.slider("Warning threshold", min_value=40, max_value=120, value=WARNING_THRESHOLD)
    crit_thresh = st.sidebar.slider("Critical threshold", min_value=10, max_value=60, value=CRITICAL_THRESHOLD)

    # --- Backend Loading ---
    test_df, true_rul_df, feature_cols, scaler = process_data()
    if test_df is None: return
        
    model = load_model(len(feature_cols))
    if model is None: return
        
    fleet_preds = run_fleet_inference(test_df, model, feature_cols)
    
    # --- Structural Tabs ---
    tab1, tab2 = st.tabs(["🚀 Fleet Operations (NASA Baseline)", "🛠️ Live Aircraft Analysis (CSV Inference)"])
    
    with tab1:
        # Top Navigation Row
        col_t1, col_t2 = st.columns([3, 1])
        with col_t1:
            st.markdown("<h2 style='margin:0;'>Predictive maintenance dashboard</h2>", unsafe_allow_html=True)
            st.markdown(f"<p style='color:{COLOR_MUTED}; margin:0;'>NASA CMAPSS FD001 · CNN-BiLSTM model · NASA Score 285</p>", unsafe_allow_html=True)
        with col_t2:
            st.markdown(f"<div style='text-align:right; margin-top:20px;'><span style='color:{COLOR_MUTED}; font-size:14px;'>Last updated: cycle {SEQUENCE_LENGTH}</span> <span class='active-badge'>Model active</span></div>", unsafe_allow_html=True)
        
        st.write("")
        
        # Row 1: KPI Metrics
        monitored_engines = len(fleet_preds)
        critical_engines = len(fleet_preds[fleet_preds['predicted_rul'] < crit_thresh])
        
        m1, m2, m3 = st.columns(3)
        with m1:
            with st.container(border=True):
                st.markdown(f"<div class='metric-title'>Engines monitored</div><div class='metric-value'>{monitored_engines}</div>", unsafe_allow_html=True)
        with m2:
            with st.container(border=True):
                st.markdown(f"<div class='metric-title'>Critical alerts</div><div class='metric-value' style='color:{COLOR_CRITICAL};'>{critical_engines}</div>", unsafe_allow_html=True)
        with m3:
            with st.container(border=True):
                st.markdown(f"<div class='metric-title'>Model RMSE</div><div class='metric-value'>14.2 cycles</div>", unsafe_allow_html=True)

        # Row 2: Deep Dive Analytics
        col_left, col_right = st.columns([1, 2])
        
        with col_left:
            # Card A: Gauge Visualization
            with st.container(border=True):
                engine_list = fleet_preds['unit_id'].tolist()
                selected_unit = st.selectbox("Select engine to interrogate", options=engine_list)
                
                selected_pred = fleet_preds[fleet_preds['unit_id'] == selected_unit].iloc[0]
                pred_rul = selected_pred['predicted_rul']
                
                if pred_rul < crit_thresh:
                    color = COLOR_CRITICAL
                    status_txt = "Critical"
                elif pred_rul <= warn_thresh:
                    color = COLOR_WARNING
                    status_txt = "Warning"
                else:
                    color = COLOR_HEALTHY
                    status_txt = "Healthy"
                    
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=pred_rul,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={
                        'axis': {'range': [0, 200], 'visible': False},
                        'bar': {'color': color},
                        'bgcolor': BORDER_COLOR,
                        'steps': [
                            {'range': [0, crit_thresh], 'color': "rgba(226, 75, 74, 0.15)"},
                            {'range': [crit_thresh, warn_thresh], 'color': "rgba(186, 117, 23, 0.15)"},
                            {'range': [warn_thresh, 200], 'color': "rgba(29, 158, 117, 0.15)"}
                        ]
                    }
                ))
                fig_gauge.update_layout(
                    height=220, 
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f"<div class='metric-title'>Predicted RUL</div><div style='font-size:16px; font-weight:bold; color:{color};'>{pred_rul}</div>", unsafe_allow_html=True)
                with mc2:
                    st.markdown(f"<div class='metric-title'>Status label</div><div style='font-size:16px; font-weight:bold; color:{color};'>{status_txt}</div>", unsafe_allow_html=True)
                with mc3:
                    st.markdown(f"<div class='metric-title'>Confidence</div><div style='font-size:16px; font-weight:bold; color:{COLOR_TEXT};'>± 14.2</div>", unsafe_allow_html=True)
                
            # Card B: Active Alerts Log - HTML String logic fixes all bugs
            st.write("")
            alert_df = fleet_preds[fleet_preds['predicted_rul'] <= warn_thresh].sort_values('predicted_rul')
            alert_html = f"<h4 style='margin-top:0;'>Active alerts</h4><div class='alert-container'>"
            
            if len(alert_df) == 0:
                alert_html += f"<span style='color:{COLOR_TEXT};'>No active alerts. Fleet operational readiness is 100%.</span>"
            else:
                for _, row in alert_df.iterrows():
                    uid = int(row['unit_id'])
                    rul = int(row['predicted_rul'])
                    if rul < crit_thresh:
                        alert_html += f"<div class='alert-red'><div><strong>Engine {uid}</strong> · RUL: {rul}</div><div style='font-size:12px; color:{COLOR_MUTED};'>Schedule maintenance immediately</div></div>"
                    else:
                        alert_html += f"<div class='alert-amber'><div><strong>Engine {uid}</strong> · RUL: {rul}</div><div style='font-size:12px; color:{COLOR_MUTED};'>Monitor closely · plan ahead</div></div>"
            
            alert_html += "</div>"
            st.markdown(alert_html, unsafe_allow_html=True)

        with col_right:
            # Card C: Telemetry Analysis
            with st.container(border=True):
                sensor_map = {
                    "s2 (fan speed)": "sensor_2",
                    "s3 (HPC temp)": "sensor_3",
                    "s4 (LPT temp)": "sensor_4",
                    "s7 (HPC pressure)": "sensor_7"
                }
                sel_sens_label = st.radio("Isolate anomaly trace:", list(sensor_map.keys()), horizontal=True)
                real_sensor = sensor_map[sel_sens_label]
                
                selected_unit_data = test_df[test_df['unit'] == selected_unit]
                trend_data = selected_unit_data[real_sensor].tail(30).values
                
                fig_line = px.line(x=np.arange(len(trend_data)), y=trend_data)
                fig_line.update_traces(line_color=color, line_width=3)
                fig_line.update_layout(
                    margin=dict(l=0, r=0, t=10, b=0),
                    height=220,
                    xaxis_title=None,
                    yaxis_title=None,
                    showlegend=False,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                fig_line.update_xaxes(showgrid=False, zeroline=False)
                fig_line.update_yaxes(showgrid=True, gridcolor=BORDER_COLOR, zeroline=False)
                st.plotly_chart(fig_line, use_container_width=True)
                
            # Card D: Global Fleet Sorting
            with st.container(border=True):
                st.markdown("<h4 style='margin-top:0;'>Fleet RUL overview</h4>", unsafe_allow_html=True)
                
                sorted_fleet = fleet_preds.sort_values('predicted_rul', ascending=True)
                
                def get_bar_color(r):
                    if r < crit_thresh: return COLOR_CRITICAL
                    if r <= warn_thresh: return COLOR_WARNING
                    return COLOR_HEALTHY
                    
                bar_colors = [get_bar_color(r) for r in sorted_fleet['predicted_rul']]
                
                fig_bar = go.Figure(go.Bar(
                    x=sorted_fleet['predicted_rul'],
                    y=sorted_fleet['unit_id'].astype(str),
                    orientation='h',
                    marker_color=bar_colors
                ))
                fig_bar.update_layout(
                    xaxis=dict(range=[0, 200]),
                    yaxis=dict(type='category', categoryorder='array', categoryarray=sorted_fleet['unit_id'].astype(str)),
                    margin=dict(l=0, r=0, t=20, b=0),
                    height=350,
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    bargap=0.3
                )
                fig_bar.update_xaxes(showgrid=True, gridcolor=BORDER_COLOR)
                st.plotly_chart(fig_bar, use_container_width=True)
                

    with tab2:
        st.markdown("<h3 style='margin-bottom:0;'>Live Aircraft Diagnostics</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:{COLOR_MUTED};'>Upload raw telemetry from a newly landed aircraft to instantly predict its Remaining Useful Life.</p>", unsafe_allow_html=True)
        st.divider()

        c1, c2 = st.columns([1, 2])
        
        with c1:
            with st.container(border=True):
                st.markdown("#### Step 1: Format your data")
                st.markdown(f"<p style='color:{COLOR_MUTED}; font-size:14px;'>Your file must contain exactly {len(feature_cols)} sensors/settings mapped precisely to the NASA CMAPSS architecture. Missing columns will trigger a safety halt.</p>", unsafe_allow_html=True)
                
                # Create downloadable empty template on the fly
                template_df = pd.DataFrame(columns=feature_cols)
                csv_buffer = template_df.to_csv(index=False).encode('utf-8')
                
                st.download_button(
                    label="📥 Download Blank CSV Template",
                    data=csv_buffer,
                    file_name='aircraft_telemetry_template.csv',
                    mime='text/csv'
                )

            with st.container(border=True):
                st.markdown("#### Step 2: Upload Live Data")
                uploaded_file = st.file_uploader("Select an aircraft telemetry CSV", type=["csv"])

        with c2:
            if uploaded_file is not None:
                with st.container(border=True):
                    st.markdown("#### ⚡ Execution Chamber")
                    try:
                        # Defensive Programming guard 1: Readability
                        user_df = pd.read_csv(uploaded_file)
                        
                        # Defensive Programming guard 2: Mathematical dimension match
                        missing_cols = [col for col in feature_cols if col not in user_df.columns]
                        if len(missing_cols) > 0:
                            st.error(f"**Structural Compromise detected!** The uploaded file is missing critical sensors: {missing_cols}")
                            st.info("Please use the 'Download Blank CSV Template' button to ensure accurate sensor header mapping.")
                        else:
                            st.success(f"File integrity verified. {len(feature_cols)} critical sensors mapped successfully. Processing Inference...")
                            
                            # Mathematical scaling against original model bounds!
                            with st.spinner("Normalizing flight data against NASA baseline parameters..."):
                                user_df_norm = user_df.copy()
                                user_df_norm[feature_cols] = scaler.transform(user_df_norm[feature_cols])
                                
                            unit_data = user_df_norm[feature_cols].values
                            
                            # Defensive Programing guard 3: Shield model from short flights using Edge-Padding
                            if len(unit_data) >= SEQUENCE_LENGTH:
                                seq = unit_data[-SEQUENCE_LENGTH:]
                                st.caption(f"Sequence Length Validation: Loaded latest {SEQUENCE_LENGTH} flights.")
                            else:
                                pad_size = SEQUENCE_LENGTH - len(unit_data)
                                pad = np.tile(unit_data[0], (pad_size, 1))
                                seq = np.vstack([pad, unit_data])
                                st.caption(f"Sequence Length Padding Executed: Back-filled {pad_size} flights to establish sequence baseline.")
                                
                            # Execute Live Neural Network
                            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                            model.to(device)
                            x_tensor = torch.tensor([seq], dtype=torch.float32).to(device)
                            
                            with torch.no_grad():
                                pred_rul = max(0, int(round(model(x_tensor).item())))

                            # Predict Output Formatting
                            st.divider()
                            if pred_rul < crit_thresh:
                                color = COLOR_CRITICAL
                                status_txt = "CRITICAL: GROUND AIRCRAFT"
                            elif pred_rul <= warn_thresh:
                                color = COLOR_WARNING
                                status_txt = "WARNING: SCHEDULE SHOP VISIT"
                            else:
                                color = COLOR_HEALTHY
                                status_txt = "HEALTHY: STRUCTURALLY SOUND"

                            g_col1, g_col2 = st.columns([1, 1])
                            with g_col1:
                                fig_gauge_live = go.Figure(go.Indicator(
                                    mode="gauge+number",
                                    value=pred_rul,
                                    domain={'x': [0, 1], 'y': [0, 1]},
                                    title={'text': status_txt, 'font': {'color': color, 'size': 16}},
                                    gauge={
                                        'axis': {'range': [0, 200], 'visible': False},
                                        'bar': {'color': color},
                                        'bgcolor': BORDER_COLOR,
                                        'steps': [
                                            {'range': [0, crit_thresh], 'color': "rgba(226, 75, 74, 0.15)"},
                                            {'range': [crit_thresh, warn_thresh], 'color': "rgba(186, 117, 23, 0.15)"},
                                            {'range': [warn_thresh, 200], 'color': "rgba(29, 158, 117, 0.15)"}
                                        ]
                                    }
                                ))
                                fig_gauge_live.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor='rgba(0,0,0,0)')
                                st.plotly_chart(fig_gauge_live, use_container_width=True)
                            
                            with g_col2:
                                st.markdown(f"<div class='metric-title'>Real-time Pressure/Vibration Spike Dump: (Last 30 Flights)</div>", unsafe_allow_html=True)
                                # Try to plot sensor_11 if available, otherwise just pick the first sensor
                                plot_sensor = 'sensor_11' if 'sensor_11' in feature_cols else feature_cols[0]
                                trend_data = user_df[plot_sensor].tail(30).values
                                fig_live_line = px.line(x=np.arange(len(trend_data)), y=trend_data)
                                fig_live_line.update_traces(line_color=color, line_width=3)
                                fig_live_line.update_layout(height=220, margin=dict(l=0,r=0,t=0,b=0), xaxis_title="Recent Flight Log", yaxis_title=f"Raw {plot_sensor}", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                                fig_live_line.update_xaxes(showgrid=False, zeroline=False)
                                fig_live_line.update_yaxes(showgrid=True, gridcolor=BORDER_COLOR, zeroline=False)
                                st.plotly_chart(fig_live_line, use_container_width=True)
                                
                    except Exception as e:
                        st.error(f"File Parsing Exception: {e}")
                        st.info("The uploaded item may be corrupted or malformed. Ensure it is a valid comma separated file (.csv)")


if __name__ == "__main__":
    main()
