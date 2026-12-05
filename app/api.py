import sys
import os
import pickle
import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from models import CNNLSTMModel
from train import load_config

app = Flask(__name__)
CORS(app)  # allows the dashboard on :8080 to call this API on :5000

BASE        = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE, '..', 'config.yaml')
MODEL_PATH  = os.path.join(BASE, '..', 'models', 'best_model.pth')
SCALER_PATH = os.path.join(BASE, '..', 'models', 'scaler.pkl')

# --- Load everything once at startup ---
config      = load_config(CONFIG_PATH)
FEATURES    = config['data']['features']   # 17 ordered feature names
SEQ_LEN     = config['data']['sequence_length']  # 40
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNNLSTMModel(input_size=len(FEATURES), hidden_size=64, num_layers=2).to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
# strict loading: a checkpoint from a different architecture must fail loudly, not load half the weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

print(f"[API] Model loaded — {len(FEATURES)} features, seq_len={SEQ_LEN}, device={DEVICE}")


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'CNN-BiLSTM', 'features': len(FEATURES), 'seq_len': SEQ_LEN})


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'Body must be a JSON object mapping feature names to numbers'}), 400

    # Build a single-cycle feature vector in the exact order the model was trained on
    try:
        row = np.array([[float(data[feat]) for feat in FEATURES]])  # (1, 17)
    except KeyError as e:
        return jsonify({'error': f'Missing feature: {e}'}), 400
    except (TypeError, ValueError) as e:
        return jsonify({'error': f'Invalid value: {e}'}), 400
    if not np.all(np.isfinite(row)):
        return jsonify({'error': 'Feature values must be finite numbers'}), 400

    # Normalize using the scaler fitted on training data only
    row_scaled = scaler.transform(row)  # (1, 17)

    # NOTE: the model was trained on 40-cycle histories. Repeating one cycle 40 times is a
    # rough approximation (measured: ~2x the RMSE of using the real last 40 cycles).
    sequence = np.tile(row_scaled, (SEQ_LEN, 1))  # (40, 17)
    X = torch.tensor(sequence[None, ...], dtype=torch.float32).to(DEVICE)  # (1, 40, 17)

    with torch.no_grad():
        pred = model(X).item()

    rul = max(0, int(round(pred)))
    status = 'critical' if rul < 30 else 'warning' if rul < 60 else 'healthy'

    return jsonify({'rul': rul, 'status': status})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
