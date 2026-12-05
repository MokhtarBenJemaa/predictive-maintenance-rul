import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # take the last time step
        return out


class CNNLSTMModel(nn.Module):
    """
    Advanced CNN-BiLSTM hybrid architecture. (Without Attention).
    - CNN layer acts as a mathematical sieve sliding over sensors to detect harsh anomaly spikes.
    - MaxPool compresses the sequence, discarding irrelevant nominal data.
    - BiLSTM processes the spikes forwards and backwards to perfectly assess remaining life.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(CNNLSTMModel, self).__init__()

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
        return out


def build_model(model_type, input_size, hidden_size=64, num_layers=2, dropout=0.2):
    """Single place that turns a model spec (saved inside every checkpoint) into a network."""
    if model_type == "cnn_lstm":
        return CNNLSTMModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    if model_type == "lstm":
        return LSTMModel(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers)
    raise ValueError(f"Unknown model_type {model_type!r} (expected 'cnn_lstm' or 'lstm')")
