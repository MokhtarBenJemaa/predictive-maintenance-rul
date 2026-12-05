# Predictive Maintenance with Deep Learning
> Predict the Remaining Useful Life (RUL) of aircraft turbofan engines using deep learning.

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

## What this project does

**Predictive Maintenance** is the practice of predicting when equipment will fail so that maintenance can be performed just in time—saving money and preventing dangerous breakdowns.

This project focuses on **RUL (Remaining Useful Life)**, which is simply the number of operational cycles (like flights for an engine) left before a machine breaks down. Knowing the RUL helps maintenance teams schedule repairs before a failure happens. 

Our model acts as an early warning system. By constantly looking at sensor data (like temperature and pressure readings), it predicts exactly how many flights an engine has left. 

## Project structure

```text
predictive_maintenance/
├── data/
│   └── raw/                   # NASA CMAPSS dataset files (FD001–FD004, included)
├── models/
│   ├── best_model.pth         # Saved weights of the trained PyTorch model
│   └── scaler.pkl             # MinMaxScaler fitted during training (used by every inference path)
├── src/
│   ├── dataset.py             # PyTorch Dataset class for feeding data to the model
│   ├── evaluate.py            # Scores the model on the holdout test set (RMSE / MAE / NASA score)
│   ├── models.py              # PyTorch definitions for LSTM and CNN-BiLSTM models
│   ├── preprocessing.py       # Loading, RUL labels, normalization, sliding windows
│   └── train.py               # The main training loop
├── app/
│   ├── app.py                 # Streamlit dashboard
│   └── api.py                 # Flask REST API (/health, /predict)
├── dashboard/                 # Static React dashboard (open index.html; Predict page calls the API)
├── config.yaml                # Editable parameters for training and data
├── requirements.txt           # List of required Python packages
└── README.md                  # This documentation file!
```

## Quickstart

Follow these steps to get the project running on your computer in under 5 minutes.

### Prerequisites
You need **Python 3.9+**, **pip**, and **git** installed on your machine.

### Setup for Windows

```powershell
# 1. Clone the repository
git clone https://github.com/MokhtarBenJemaa/predictive-maintenance-rul.git
cd predictive-maintenance-rul

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (CMAPSS data is already in data/raw/), then score it on the test set
python src/train.py
python src/evaluate.py

# 5. Launch dashboard
streamlit run app/app.py
```

### Setup for Mac / Linux

```bash
# 1. Clone the repository
git clone https://github.com/MokhtarBenJemaa/predictive-maintenance-rul.git
cd predictive-maintenance-rul

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (CMAPSS data is already in data/raw/), then score it on the test set
python src/train.py
python src/evaluate.py

# 5. Launch dashboard
streamlit run app/app.py
```

## How it works

- **Data Pipeline:** We use a *sliding window* approach, taking the last 40 cycles of sensor readings to predict the RUL. Training uses FD001 + FD003 (same operating condition), split 80/20 **by engine** so no engine appears in both train and validation. Sensors are min-max normalized with a scaler fitted on training engines only and saved to `models/scaler.pkl`. The target RUL is capped at 125 cycles (piecewise-linear degradation).
- **Model Architecture:** The default model is a CNN-BiLSTM: a 1D convolution over time extracts local patterns, max-pooling halves the sequence, a 2-layer bidirectional LSTM models the trend, and two dense layers output the predicted RUL. A plain LSTM baseline is available with `model_type: "lstm"`.
- **Loss Function:** The model is trained directly on the NASA scoring function. *It penalizes late predictions more heavily than early ones, because overestimating an engine's remaining life can lead to failure, whereas underestimating it only means earlier maintenance.*
- **Key Metrics:** 
  - **RMSE (Root Mean Squared Error):** Standard error measurement.
  - **MAE (Mean Absolute Error):** How many flights our prediction is off by on average.
  - **NASA Scoring Function:** An exponential penalty function that harshly penalizes over-estimating the RUL, with $d_i = \text{predicted}_i - \text{true}_i$:
  $$Score = \sum_{d_i < 0} \left( e^{-\frac{d_i}{13}} - 1 \right) + \sum_{d_i \ge 0} \left( e^{\frac{d_i}{10}} - 1 \right)$$

## Results

Measured with `python src/evaluate.py` on the official holdout test sets (one engine = one prediction at its last recorded cycle; set `dataset_name: "FD003"` in `config.yaml` to score FD003). Single training run, seed 42.

| Test set | RMSE | MAE | NASA Score |
| :--- | :--- | :--- | :--- |
| FD001 (100 engines) | 14.37 | 10.19 | 307 |
| FD003 (100 engines) | 13.61 | 10.03 | 271 |

Many papers also cap the *true* test RUL at 125 before scoring; with that convention the FD001 RMSE is 12.82. State which convention you use when comparing against published numbers.

## Configuration

All training and data generation parameters are located in `config.yaml`. Before running data scripts or training loops, you can adjust these:

```yaml
data:
  # The informative sensors/settings fed to the model (flatlined sensors dropped)
  features: ['setting_1', 'setting_2', 'sensor_2', ...]   # 17 columns, see config.yaml
  # The length of the sliding window (number of past cycles) to look at
  sequence_length: 40
  # Maximum cap on RUL to improve early-life prediction stability
  rul_max_cap: 125
  # Which CMAPSS sub-dataset to use (FD001 to FD004)
  dataset_name: "FD001"
  # Additional datasets to combine with the primary one during training ([] to disable)
  extra_datasets: ["FD003"]

training:
  # The deep learning model to run (choose "lstm" or "cnn_lstm")
  model_type: "cnn_lstm"
  # How many sequences to process at once during training
  batch_size: 64
  # The learning rate for the optimizer
  learning_rate: 0.001
  # The maximum number of full passes over the training data
  epochs: 100
  # Percentage of neurons to drop during training to avoid overfitting
  dropout_rate: 0.2
  # Number of epochs with no val improvement before stopping training early
  early_stopping_patience: 15

system:
  # Set the random seed to make results reproducible 
  seed: 42
```

## Streamlit dashboard

The interactive dashboard allows anyone to see the models working in real-time. Features include:
- **RUL Gauge:** A color-coded visual showing the predicted number of flights remaining.
- **Sensor Trend Charts:** Interactive graphs displaying how vital sensors (like temperature or vibration) have degraded over time.
- **Failure Alert:** A warning banner that automatically appears if the predicted RUL drops below a dangerous threshold.

## Roadmap

- [x] Scaffold core project structure
- [x] Implement CMAPSS data loading and sliding windows (`Dataset`)
- [x] Build custom exponential NASA Scoring loss function
- [x] Train baseline LSTM model with `ReduceLROnPlateau` scheduler
- [x] Create strict benchmarking logic (`evaluate.py`)
- [x] Build interactive Streamlit dashboard (`app/app.py`)
- [x] Add FD003 to training (same operating condition as FD001)
- [x] Build a REST API (Flask, `app/api.py`)
- [ ] Add FD002 / FD004 (six operating conditions: needs per-condition normalization)
- [ ] Build a Transformer-based model architecture
- [ ] Export model to ONNX for fast inference
- [ ] Dockerize the environment for deployment



## License

MIT, see [LICENSE](LICENSE).
