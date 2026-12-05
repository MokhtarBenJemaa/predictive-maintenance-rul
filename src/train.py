import os
import yaml
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

# Internal local imports from src modules
from preprocessing import load_and_combine_datasets, add_rul, normalize_features, create_sequences
from dataset import CMAPSSDataset
from models import LSTMModel, CNNLSTMModel


class NASAScore(nn.Module):
    """
    Custom PyTorch Loss Function for the NASA CMAPSS dataset.
    Penalizes late predictions (d >= 0) exponentially more aggressively than early ones (d < 0).
    """
    def __init__(self) -> None:
        super(NASAScore, self).__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Computes the NASA Score loss.
        """
        d = y_pred - y_true
        
        # Clamp differences so dramatic exponents don't overflow during early training instability
        d = torch.clamp(d, min=-100.0, max=100.0)
        
        # Calculate early predictions mask (d < 0) and late predictions mask (d >= 0)
        early_mask = d < 0
        late_mask = d >= 0
        
        # NASA formula exponential penalties
        early_loss = torch.exp(-d[early_mask] / 13.0) - 1.0
        late_loss = torch.exp(d[late_mask] / 10.0) - 1.0
        
        # Combine and sum the losses exactly as the NASA specification demands
        return torch.sum(early_loss) + torch.sum(late_loss)


def split_by_unit(df: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataframe into training and validation sets strictly by engine unit.
    This completely isolates engines, preventing temporal data leakage between the two sets.
    """
    np.random.seed(seed)
    units = df['unit'].unique()
    np.random.shuffle(units)
    
    split_idx = int(len(units) * train_ratio)
    train_units = units[:split_idx]
    val_units = units[split_idx:]
    
    train_df = df[df['unit'].isin(train_units)].copy()
    val_df = df[df['unit'].isin(val_units)].copy()
    
    return train_df, val_df


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Loads all hyperparameters and settings from a YAML configuration file.
    """
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def train_pipeline() -> None:
    """
    Main pipeline execution for training the predictive maintenance deep learning model.
    """
    # 1. Load Configurations using pyyaml
    config = load_config("config.yaml")
    data_cfg = config['data']
    train_cfg = config['training']
    sys_cfg = config['system']
    
    # Set PyTorch's random seeds to guarantee experiment reproducibility
    torch.manual_seed(sys_cfg['seed'])
    
    # 2. Data Loading & Preprocessing
    extra_datasets = data_cfg.get('extra_datasets', [])
    print(f"Loading dataset: {data_cfg['dataset_name']}" + (f" + {extra_datasets}" if extra_datasets else "") + "...")
    df = load_and_combine_datasets(data_cfg['dataset_name'], extra_datasets)
    df = add_rul(df, max_rul_cap=data_cfg['rul_max_cap'])
    
    # 3. Secure 80/20 Train/Validation Split
    train_df, val_df = split_by_unit(df, train_ratio=0.8, seed=sys_cfg['seed'])
    print(f"Data successfuly split. Train engines: {len(train_df['unit'].unique())}, Val engines: {len(val_df['unit'].unique())}")
    
    # 4. Normalize Sensors
    # Extract only the highly informative feature columns defined in config (drops useless noise)
    feature_cols = data_cfg['features']
    train_df, val_df, scaler = normalize_features(train_df, val_df, feature_cols)

    # Persist the scaler so evaluate.py uses the exact same normalization bounds
    scaler_path = os.path.join("models", "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to {scaler_path}")
    
    # 5. Extract Sliding Sequences
    print(f"Extracting sliding sequences of length {data_cfg['sequence_length']}...")
    X_train, y_train = create_sequences(train_df, data_cfg['sequence_length'], feature_cols)
    X_val, y_val = create_sequences(val_df, data_cfg['sequence_length'], feature_cols)
    
    # Bundle features and targets into custom PyTorch DataLoaders
    train_dataset = CMAPSSDataset(X_train, y_train)
    val_dataset = CMAPSSDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=train_cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg['batch_size'], shuffle=False)
    
    # 6. Initialize the Deep Learning Model, Metrics, and Optimizer
    num_features = len(feature_cols)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device architecture: {device}")
    
    if train_cfg.get('model_type') == 'cnn_lstm':
        print("Initializing High-Performance CNN-LSTM Architecture...")
        model = CNNLSTMModel(
            input_size=num_features,
            hidden_size=64,
            num_layers=2,
            dropout=train_cfg.get('dropout_rate', 0.2)
        ).to(device)
    else:
        model = LSTMModel(input_size=num_features, hidden_size=64, num_layers=2).to(device)
    
    # Instantiate the primary NASA loss and a standard MSE loss for readable benchmarking
    nasa_criterion = NASAScore()
    rmse_criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])
    
    # 7. Add ReduceLROnPlateau Scheduler
    # Cuts the learning rate by a factor of 0.5 whenever validation loss stalls for 5 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=5, 
        min_lr=1e-6
    )
    
    # Ensure the directory exists to save output weights safely
    os.makedirs("models", exist_ok=True)
    best_val_loss = float('inf')
    early_stop_patience = train_cfg.get('early_stopping_patience', 15)
    patience_counter = 0

    # 8. Main Training Loop
    print("\nStarting Epoch Iterations...")
    for epoch in range(1, train_cfg['epochs'] + 1):
        
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_mse_sum = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Forward pass: execute predictions
            y_pred = model(X_batch)
            
            # Application of NASA loss function
            loss = nasa_criterion(y_pred, y_batch)
            
            # Backpropagation: compute gradients and step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Aggregate loss totals to calculate average correctly
            train_loss += loss.item()
            train_mse_sum += rmse_criterion(y_pred, y_batch).item() * len(y_batch)
            
        # Total loss averaged over all batch sequences
        avg_train_loss = train_loss / len(train_loader.dataset)
        train_rmse = (train_mse_sum / len(train_loader.dataset)) ** 0.5
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_mse_sum = 0.0
        
        # Freeze network and gradients strictly for validation assessment
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                y_pred = model(X_batch)
                loss = nasa_criterion(y_pred, y_batch)
                
                val_loss += loss.item()
                val_mse_sum += rmse_criterion(y_pred, y_batch).item() * len(y_batch)
                
        avg_val_loss = val_loss / len(val_loader.dataset)
        val_rmse = (val_mse_sum / len(val_loader.dataset)) ** 0.5
        
        # Advance the dynamic learning rate scheduler
        scheduler.step(avg_val_loss)
        
        # Broadcast continuous telemetry metrics
        print(f"Epoch {epoch:03d} | Train NASA Loss: {avg_train_loss:8.4f} (RMSE: {train_rmse:.2f}) | Val NASA Loss: {avg_val_loss:8.4f} (RMSE: {val_rmse:.2f})")
        
        # 9. Track, Document, and Save the Best Performant Checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            checkpoint_path = os.path.join("models", "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss
            }, checkpoint_path)
            print(f"  --> New best model saved at epoch {epoch} (val NASA loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered: no improvement for {early_stop_patience} consecutive epochs.")
                break

    # 10. Conclusion and Test Redirection
    print("\nTraining Complete!")
    print(f"Best recorded validation NASA loss: {best_val_loss:.4f}. Checkpoint securely saved to models/best_model.pth")
    print(">>> Reminder: Run evaluate.py to test against the true holdout dataset (test_FD001.txt) <<<")

if __name__ == "__main__":
    train_pipeline()
