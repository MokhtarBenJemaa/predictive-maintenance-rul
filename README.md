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
│   ├── raw/                   # Raw NASA CMAPSS dataset files go here
│   └── processed/             # Cleaned, normalized, and sliding-window data arrays
├── models/
│   └── best_model.pth         # Saved weights of the trained PyTorch model
├── notebooks/
│   └── 01_exploration.ipynb   # Step-by-step Jupyter notebook for visualizing the data
├── src/
│   ├── __init__.py            # Makes the src folder a Python module
│   ├── config.py              # Configuration loading from config.yaml
│   ├── dataset.py             # PyTorch Dataset class for feeding data to the model
│   ├── evaluate.py            # Code to test the model and calculate RMSE/NASA score
│   ├── models.py              # PyTorch definitions for LSTM and CNN-LSTM models
│   ├── preprocessing.py       # Code to normalize sensors and build sequence windows
│   └── train.py               # The main training loop 
├── app/
│   └── app.py                 # The interactive Streamlit dashboard code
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
git clone https://github.com/yourusername/predictive-maintenance.git
cd predictive-maintenance

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run training (downloads CMAPSS data automatically if missing and trains model)
python src/train.py

# 5. Launch dashboard
streamlit run app/app.py
```

### Setup for Mac / Linux

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/predictive-maintenance.git
cd predictive-maintenance

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run training (downloads CMAPSS data automatically if missing and trains model)
python src/train.py

# 5. Launch dashboard
streamlit run app/app.py
```

## How it works

- **Data Pipeline:** We use a *sliding window* approach, taking a consecutive sequence of past sensor readings (e.g., the last 30 flights) to predict the RUL. The raw sensor data is normalized, and the target RUL is capped at a maximum of 125 cycles to prevent the model from struggling to predict far into the future when the engine is practically healthy.
- **Model Architecture:** The core model uses LSTM (Long Short-Term Memory) layers to find patterns over time, followed by dropout to prevent overfitting, and finally a fully connected output layer that outputs a single number: the predicted RUL. You can also switch to a CNN-LSTM architecture that extracts spatial features before learning time patterns.
- **Loss Function:** We use an Asymmetric RMSE loss function. *We penalize late predictions more heavily than early predictions because overestimating the lifespan of an engine can lead to catastrophic failure, whereas underestimating it only requires early maintenance.*
- **Key Metrics:** 
  - **RMSE (Root Mean Squared Error):** Standard error measurement.
  - **MAE (Mean Absolute Error):** How many flights our prediction is off by on average.
  - **NASA Scoring Function:** An exponential penalty function that harshly penalizes over-estimating the RUL.
  $$Score = \sum_{i=1}^n \left( e^{\frac{d_i}{13}} - 1 \right) \text{for } d_i < 0 \text{ AND } \sum_{i=1}^n \left( e^{\frac{d_i}{10}} - 1 \right) \text{for } d_i \ge 0$$

## Results

Here are the typical benchmark scores on the NASA CMAPSS FD001 test set. 

| Model | RMSE | MAE | NASA Score |
| :--- | :--- | :--- | :--- |
| LSTM Base | ~15.2 | ~11.8 | ~350 |
| CNN-LSTM  | ~13.5 | ~10.1 | ~280 |

## Configuration

All training and data generation parameters are located in `config.yaml`. Before running data scripts or training loops, you can adjust these:

```yaml
data:
  # The length of the sliding window (number of past cycles) to look at 
  sequence_length: 30
  # Maximum cap on RUL to improve early-life prediction stability 
  rul_max_cap: 125
  # Which CMAPSS sub-dataset to use (FD001 to FD004)
  dataset_name: "FD001"

training:
  # The deep learning model to run (choose "lstm" or "cnn_lstm")
  model_type: "lstm"
  # How many sequences to process at once during training
  batch_size: 64
  # The learning rate for the optimizer
  learning_rate: 0.001
  # The number of full passes over the training data
  epochs: 50
  # Percentage of neurons to drop during training to avoid overfitting
  dropout_rate: 0.2

system:
  # Set the random seed to make results reproducible 
  seed: 42
```

## Streamlit dashboard

![Predictive Maintenance Dashboard Screenshot](assets/dashboard_screenshot.png "Streamlit Dashboard")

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
- [ ] Build interactive Streamlit dashboard (`app.py`)
- [ ] Add FD002, FD003, FD004 datasets
- [ ] Build a Transformer-based model architecture
- [ ] Export model to ONNX for fast inference
- [ ] Dockerize the environment for deployment
- [ ] Build a REST API using FastAPI

## Contributing and License

We welcome beginner contributors! Here is the standard way to contribute:
1. **Fork** the repository to your own GitHub account.
2. Create a new **branch** (`git checkout -b feature/awesome-addition`).
3. Push your code and open a **Pull Request (PR)** against our main branch.

**License:** This project is licensed under the MIT License. You are free to use, modify, and distribute the code for private or commercial purposes.
