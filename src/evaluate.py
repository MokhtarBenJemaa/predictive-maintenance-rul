import os
import pickle
import torch
import pandas as pd
import numpy as np

# Internal local imports from src modules
from preprocessing import load_cmapss_data
from train import NASAScore, load_config
from models import LSTMModel, CNNLSTMModel

def evaluate_pipeline() -> None:
    """
    Evaluates our trained model purely on the blind, unseen holdout test dataset.
    This gives the official benchmark scoring (RMSE and NASA Score).
    """
    # 1. Load configuration and file paths
    config = load_config("config.yaml")
    data_cfg = config['data']
    seq_length = data_cfg['sequence_length']
    
    test_path = os.path.join("data", "raw", f"test_{data_cfg['dataset_name']}.txt")
    train_path = os.path.join("data", "raw", f"train_{data_cfg['dataset_name']}.txt")
    rul_path = os.path.join("data", "raw", f"RUL_{data_cfg['dataset_name']}.txt")
    
    if not os.path.exists(test_path) or not os.path.exists(rul_path):
        raise FileNotFoundError("Test or RUL files are missing in data/raw/. Please download them first.")
        
    print("Loading True Test Data and RUL Answer Key...")
    test_df = load_cmapss_data(test_path)

    # Load the official answers
    true_rul_df = pd.read_csv(rul_path, header=None, names=['rul'])
    true_rul_array = true_rul_df['rul'].values

    # Use only the highly informative features specified in config (dropped flatlines)
    feature_cols = data_cfg['features']

    print("Applying Normalization...")
    # Load the scaler fitted during training — guarantees identical normalization bounds
    scaler_path = os.path.join("models", "scaler.pkl")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train.py first to generate it.")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    
    print(f"Extracting final {seq_length}-flight sequences for each engine...")
    X_test = []
    
    # 2. Sequence Extraction & Padding
    # For testing, we only care about predicting the very last recorded timestamp 
    # of each engine, because that single timestamp corresponds to the RUL answer key!
    for unit_id in test_df['unit'].unique():
        unit_df = test_df[test_df['unit'] == unit_id]
        features = unit_df[feature_cols].values
        
        # If the engine has enough flights, grab the final block
        if len(features) >= seq_length:
            last_sequence = features[-seq_length:]
        else:
            # Edge-padding for short engines! 
            # We must repeat the first recorded flight instead of using Zeroes.
            # Zeroes create a huge artificial cliff that the CNN mathematically interprets as a catastrophic engine failure!
            pad_size = seq_length - len(features)
            first_flight = features[0]
            pad = np.tile(first_flight, (pad_size, 1))
            last_sequence = np.vstack([pad, features]) # Stack the edge padding ON TOP
            
        X_test.append(last_sequence)
        
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(true_rul_array, dtype=np.float32)
    
    # 3. Model Loading
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_cfg = config['training']
    if train_cfg.get('model_type') == 'cnn_lstm':
        model = CNNLSTMModel(
            input_size=len(feature_cols), 
            hidden_size=64, 
            num_layers=2, 
            dropout=train_cfg.get('dropout_rate', 0.2)
        ).to(device)
    else:
        model = LSTMModel(input_size=len(feature_cols), hidden_size=64, num_layers=2).to(device)
    
    checkpoint_path = os.path.join("models", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}. Run train.py first to train!")
        
    print(f"Loading certified trained weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Lock the network (Disables dropout, locks gradients)
    model.eval()
    
    # 4. Evaluation & Scoring
    print("Evaluating network against official NASA testing benchmark...")
    X_tensor = torch.tensor(X_test).to(device)
    y_tensor = torch.tensor(y_test).unsqueeze(1).to(device)
    
    with torch.no_grad():
        y_pred = model(X_tensor)
        
        nasa_criterion = NASAScore()
        nasa_loss = nasa_criterion(y_pred, y_tensor)
        
        mse = torch.mean((y_pred - y_tensor)**2)
        rmse = torch.sqrt(mse)
        mae = torch.mean(torch.abs(y_pred - y_tensor))
        
    print("\n===============================")
    print("====== TEST SET RESULTS ======")
    print("===============================")
    print(f"NASA Score:  {nasa_loss.item():,.2f}")
    print(f"RMSE:        {rmse.item():.3f}")
    print(f"MAE:         {mae.item():.3f}")
    print("===============================\n")

if __name__ == "__main__":
    evaluate_pipeline()
