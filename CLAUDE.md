# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All scripts must be run **from the project root** (they open `config.yaml`, `data/raw/` and `models/` by relative path; running from `src/` fails with FileNotFoundError). Python puts the script's folder (`src/`) on the path, so the `from preprocessing import ...` imports work:

```bash
# Train the model (writes models/best_model.pth and models/scaler.pkl)
python src/train.py

# Evaluate on the holdout test set (requires a trained checkpoint)
python src/evaluate.py

# Streamlit dashboard / Flask API (port 5000)
streamlit run app/app.py
python app/api.py
```

Every inference path must load `models/scaler.pkl` (never re-fit a scaler) and use `data.sequence_length` from config, and `models.py` must match the architecture the checkpoint was trained with. Retrain after any architecture change.

The virtual environment is in `venv/`. Activate it before running:
```bash
# Windows
venv\Scripts\activate
```

## Architecture

This project predicts **Remaining Useful Life (RUL)** of jet engines using the NASA CMAPSS dataset.

### Data flow

```
data/raw/train_FD00X.txt  →  preprocessing.py  →  dataset.py  →  train.py
data/raw/test_FD00X.txt   →  preprocessing.py  →  evaluate.py
data/raw/RUL_FD00X.txt    →  (ground truth labels for evaluation)
```

1. **`preprocessing.py`** — Loads raw space-delimited CMAPSS text files, computes RUL via `add_rul()` (piecewise-linear, capped at `rul_max_cap=125`), normalizes sensors with `MinMaxScaler` (fit on train only), and extracts sliding-window sequences per engine unit to prevent cross-engine leakage.

2. **`dataset.py`** — `CMAPSSDataset` wraps numpy arrays as a PyTorch `Dataset`. Targets are unsqueezed to shape `(N, 1)`.

3. **`models.py`** — Two models:
   - `LSTMModel`: Simple baseline LSTM → linear head.
   - `CNNLSTMModel` (default): `Conv1d` over the time axis (shape permuted to `(B, sensors, T)`) → `ReLU` → `MaxPool1d` (halves sequence) → permute back → **BiLSTM** → dropout → two FC layers. BiLSTM output is `hidden_size * 2` wide.

4. **`train.py`** — Full training pipeline: loads `config.yaml`, 80/20 split by engine unit (not by time), trains with `NASAScore` loss (asymmetric: penalizes late predictions exponentially harder than early ones via `exp(d/10)` vs `exp(-d/13)`), secondary RMSE for logging, `ReduceLROnPlateau` scheduler (factor=0.5, patience=5), saves best checkpoint to `models/best_model.pth`.

5. **`evaluate.py`** — Loads the holdout test set, pads short engine sequences by repeating the first flight (not zeros, to avoid false CNN spikes), predicts RUL for only the final timestep of each engine, reports NASA Score / RMSE / MAE.

### Configuration

All hyperparameters live in **`config.yaml`** (project root). Key settings:
- `data.dataset_name`: which CMAPSS subset to use (`FD001`–`FD004`)
- `data.features`: the 17 informative sensors (7 flatlined sensors were dropped)
- `training.model_type`: `"lstm"` or `"cnn_lstm"`

### Important design decisions

- **Train/val split is by engine unit** (`split_by_unit` in `train.py`), not by time — prevents temporal leakage.
- **Scaler is always fit on training data only** — test data is only transformed, never used to fit.
- **Short-sequence padding uses first-flight repetition**, not zeros — zeros cause false CNN anomaly spikes.
- The `NASAScore` loss clamps differences to `[-100, 100]` to prevent overflow during early training.
