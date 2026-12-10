import math

import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2, output_offset=0.0, output_scale=1.0):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        # Plain floats, not parameters: they come from the model spec and are not in the state dict
        self.output_offset = float(output_offset)
        self.output_scale = float(output_scale)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # take the last time step
        return self.output_offset + self.output_scale * out


class CNNLSTMModel(nn.Module):
    """
    Advanced CNN-BiLSTM hybrid architecture. (Without Attention).
    - CNN layer acts as a mathematical sieve sliding over sensors to detect harsh anomaly spikes.
    - MaxPool compresses the sequence, discarding irrelevant nominal data.
    - BiLSTM processes the spikes forwards and backwards to perfectly assess remaining life.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, output_offset=0.0, output_scale=1.0):
        super(CNNLSTMModel, self).__init__()
        # Plain floats, not parameters: they come from the model spec and are not in the state dict
        self.output_offset = float(output_offset)
        self.output_scale = float(output_scale)

        # 1D Convolution over the time axis
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        # Max pool cuts sequence length in half, summarizing the worst spikes
        self.maxpool = nn.MaxPool1d(kernel_size=2)

        # BiLSTM processes the extracted features forward AND backward
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # Deep fully connected layers with heavy dropout to prevent memorization (overfitting)
        self.dropout = nn.Dropout(dropout)
        # Because the LSTM is bidirectional, the output size is perfectly doubled
        self.fc1 = nn.Linear(hidden_size * 2, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # Neural Network inputs arrive as (Batch, Seq length, Sensors)
        # PyTorch Conv1d technically expects (Batch, Channels/Sensors, Seq length), so we permute.
        x = x.permute(0, 2, 1)

        # Detect anomaly edges
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Permute back to standard format for the LSTM
        x = x.permute(0, 2, 1)

        # Track spike frequency over time
        lstm_out, _ = self.lstm(x)

        # Grab the concentrated memory state of the very last timestep
        out = lstm_out[:, -1, :]

        # Push through the final dense network with blindfolds (dropout)
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return self.output_offset + self.output_scale * out


class TransformerModel(nn.Module):
    """
    Transformer encoder over the window of cycles.
    - A linear layer maps each cycle's inputs to hidden_size; sinusoidal position codes tell the
      encoder the order of the cycles (computed on the fly, so they are not weights).
    - Pre-norm encoder layers (more stable to train than post-norm), 4 attention heads.
    - The head reads the last cycle's state (the engine now) and the average over the window.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, heads=4, output_offset=0.0, output_scale=1.0):
        super().__init__()
        self.output_offset = float(output_offset)
        self.output_scale = float(output_scale)
        self.hidden_size = hidden_size
        self.proj = nn.Linear(input_size, hidden_size)
        layer = nn.TransformerEncoderLayer(hidden_size, heads, dim_feedforward=2 * hidden_size, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(2 * hidden_size, 1)

    def positions(self, length, device):
        pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, self.hidden_size, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / self.hidden_size))
        pe = torch.zeros(length, self.hidden_size, device=device)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        return pe

    def forward(self, x):
        h = self.proj(x) + self.positions(x.shape[1], x.device)
        h = self.norm(self.encoder(h))
        out = self.fc(torch.cat([h[:, -1, :], h.mean(dim=1)], dim=1))
        return self.output_offset + self.output_scale * out


MODEL_TYPES = ("lstm", "cnn_lstm", "transformer")


def build_model(model_type, input_size, hidden_size=64, num_layers=2, dropout=0.2, output_offset=0.0, output_scale=1.0, heads=4):
    """
    Single place that turns a model spec (saved inside every checkpoint) into a network.

    The network predicts RUL in standardized units and its output is mapped back with
    output_offset + output_scale * y (the training-target mean and standard deviation). Without it
    the net starts near 0 while targets average ~80 cycles, and it reaches that scale by saturating
    its LSTM states instead of moving the output bias, which can freeze training on a constant
    prediction. Checkpoints saved without these keys use the defaults (0, 1): unchanged behaviour.
    """
    head = {"output_offset": output_offset, "output_scale": output_scale}
    if model_type == "cnn_lstm":
        return CNNLSTMModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, **head)
    if model_type == "lstm":
        return LSTMModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, **head)
    if model_type == "transformer":
        return TransformerModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, heads=heads, **head)
    raise ValueError(f"Unknown model_type {model_type!r} (expected one of {MODEL_TYPES})")
