"""
Shared inference code for evaluate.py, the Flask API and the Streamlit app.

Every entry point must preprocess exactly like training did (same saved scaler, same window
length, same padding, same architecture). Keeping that logic in one place is what prevents the
silent train/serve drift this project had before.
"""
import os
import pickle

import numpy as np
import pandas as pd
import torch

from models import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(ROOT, "models", "best_model.pth")
DEFAULT_SCALER_PATH = os.path.join(ROOT, "models", "scaler.pkl")


def build_window(features, seq_len):
    """
    Returns the last `seq_len` cycles of an engine's (already scaled) history, shape (seq_len, F).
    Shorter histories are padded at the front by repeating the first cycle, not zeros:
    zeros create an artificial cliff the model reads as a failure signature.
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("An engine history needs at least one cycle, shape (n_cycles, n_features)")
    if len(features) >= seq_len:
        return features[-seq_len:]
    pad = np.repeat(features[:1], seq_len - len(features), axis=0)
    return np.vstack([pad, features])


def model_spec_from_config(config):
    """Architecture description used when building a model for training."""
    train_cfg = config["training"]
    return {
        "model_type": train_cfg.get("model_type", "cnn_lstm"),
        "input_size": len(config["data"]["features"]),
        "hidden_size": train_cfg.get("hidden_size", 64),
        "num_layers": train_cfg.get("num_layers", 2),
        "dropout": train_cfg.get("dropout_rate", 0.2),
    }


def health_status(rul):
    """Maintenance status thresholds shared by every UI."""
    return "critical" if rul < 30 else "warning" if rul < 60 else "healthy"


class Predictor:
    """Loads a checkpoint + its scaler once and predicts RUL from raw (unscaled) sensor cycles."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, scaler_path=DEFAULT_SCALER_PATH, config=None, device="cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(model_path, map_location=self.device)

        # Checkpoints written by train.py carry their own architecture, features and window length.
        # Older checkpoints fall back to config.yaml.
        if "model_spec" in checkpoint:
            self.spec = checkpoint["model_spec"]
            self.features = list(checkpoint["features"])
            self.seq_len = int(checkpoint["sequence_length"])
        elif config is not None:
            self.spec = model_spec_from_config(config)
            self.features = list(config["data"]["features"])
            self.seq_len = int(config["data"]["sequence_length"])
        else:
            raise ValueError(f"{model_path} has no model_spec; pass the config it was trained with")

        self.model = build_model(**self.spec).to(self.device)
        # strict=True (default): a checkpoint from a different architecture must fail loudly
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.checkpoint_info = {k: checkpoint[k] for k in ("epoch", "best_val_loss", "seed") if k in checkpoint}

        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        if self.scaler.n_features_in_ != len(self.features):
            raise ValueError(
                f"Scaler expects {self.scaler.n_features_in_} features but the model uses {len(self.features)}"
            )

    # --- preprocessing -------------------------------------------------------------------------
    def scale(self, raw):
        """Scale raw sensor values (DataFrame with feature columns, or array in feature order)."""
        if isinstance(raw, pd.DataFrame):
            raw = raw[self.features]
        else:
            raw = pd.DataFrame(np.asarray(raw, dtype=np.float64).reshape(-1, len(self.features)), columns=self.features)
        return self.scaler.transform(raw).astype(np.float32)

    # --- prediction ----------------------------------------------------------------------------
    @torch.no_grad()
    def predict_windows(self, windows):
        """Raw model output for a batch of scaled windows, shape (N, seq_len, F) -> (N,)."""
        x = torch.as_tensor(np.asarray(windows, dtype=np.float32), device=self.device)
        return self.model(x).squeeze(1).cpu().numpy()

    def predict_history(self, raw_cycles):
        """Predicted RUL after the last cycle of one engine's raw history (n_cycles, F)."""
        return float(self.predict_windows(build_window(self.scale(raw_cycles), self.seq_len)[None])[0])

    def predict_trajectory(self, raw_cycles):
        """Predicted RUL after each cycle 1..n of one engine (what the model would have said over time)."""
        scaled = self.scale(raw_cycles)
        windows = np.stack([build_window(scaled[: t + 1], self.seq_len) for t in range(len(scaled))])
        return self.predict_windows(windows)

    def predict_units(self, df):
        """One prediction per engine (at its last recorded cycle) for a CMAPSS-style DataFrame."""
        scaled = self.scale(df)
        units = df["unit"].to_numpy()
        order = pd.unique(units)
        windows = np.stack([build_window(scaled[units == u], self.seq_len) for u in order])
        return pd.DataFrame({
            "unit": order.astype(int),
            "n_cycles": [int((units == u).sum()) for u in order],
            "predicted_rul": self.predict_windows(windows),
        })
