# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

> Predict how many flight cycles an aircraft engine has left before failure, from its sensor history (NASA CMAPSS).

[![CI](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)
![License](https://img.shields.io/badge/license-MIT-green)

**Predictive maintenance** means servicing equipment just before it would fail, rather than on a fixed schedule or after a breakdown. This project estimates the **Remaining Useful Life (RUL)** of a turbofan engine, the number of operating cycles left before failure. It reads the engine's recent sensor readings (temperatures, pressures, fan speeds) and runs them through an LSTM network.

The project includes:

- a reproducible training pipeline;
- a seed and hyper-parameter study with simple baselines;
- a Flask API;
- a React dashboard and a Streamlit demo;
- tests that guard the model's accuracy in CI.

## Results

Scored with `python src/evaluate.py` on the official holdout test sets. Each of the 100 test engines gets one prediction, made at its last recorded cycle.

**Shipped model:** a 2-layer LSTM with a 40-cycle window and hidden size 64 (54,593 parameters). It is seed 44 of the chosen configuration.

| Test set | RMSE | MAE | NASA score | RMSE, true RUL capped at 125 | Bias | Within ±10 cycles |
| :-- | --: | --: | --: | --: | --: | --: |
| FD001 | 14.51 | 10.01 | 280 | 12.75 | −3.5 | 66% |
| FD003 | 14.05 | 9.89 | 274 | 11.96 | −2.5 | 68% |

A negative bias means the model predicts failure a little early. That is the safe direction, and it is what the training loss encourages.

### Seed and hyper-parameter study

Each configuration was trained with 3 seeds (5 for the leading one) and is reported as mean ± standard deviation. The model was chosen **on validation only**. The test columns were not used for choosing. Full table: [results/summary.md](results/summary.md). Raw runs: [results/experiments.csv](results/experiments.csv).

| Configuration | Seeds | Validation NASA per window ↓ | FD001 RMSE | FD001 NASA | FD003 RMSE |
| :-- | --: | --: | --: | --: | --: |
| Plain LSTM, window 40, hidden 64 **(shipped)** | 5 | 1.89 ± 0.04 | 14.45 ± 0.22 | 294 ± 27 | 14.13 ± 0.43 |
| CNN-BiLSTM, window 50, hidden 64 | 3 | 1.96 ± 0.09 | 15.93 ± 0.87 | 355 ± 34 | 14.75 ± 0.78 |
| CNN-BiLSTM, window 40, hidden 64 | 3 | 2.07 ± 0.10 | 14.86 ± 0.14 | 306 ± 18 | 14.77 ± 0.26 |
| CNN-BiLSTM, window 40, hidden 32 | 3 | 2.09 ± 0.12 | 14.65 ± 0.35 | 314 ± 13 | 14.68 ± 0.76 |
| CNN-BiLSTM, window 40, hidden 128 | 3 | 2.12 ± 0.23 | 14.63 ± 0.50 | 319 ± 21 | 14.57 ± 0.68 |
| Gradient boosting on window summaries (baseline) | 3 | 2.30 ± 0.33 | 13.67 ± 0.22 | 303 ± 32 | 12.85 ± 0.56 |
| CNN-BiLSTM, window 30, hidden 64 | 3 | 2.38 ± 0.34 | 14.40 ± 0.06 | 292 ± 7 | 14.48 ± 0.73 |
| Predict the mean RUL (baseline) | 3 | 265 ± 31 | 42.3 ± 0.1 | 23718 ± 746 | 42.1 ± 0.1 |

What the study shows:

- **The plain LSTM wins once training is stable.** It is the best configuration on validation and the most consistent across seeds. On the test sets it has the lowest FD003 RMSE of the networks and ties the best CNN-BiLSTM on FD001 (14.45 against 14.40). It is also small: about 3 times fewer parameters than the hidden-64 CNN-BiLSTM, and 10 times fewer than the hidden-128 one. In the first version of the study, it never trained (see below).
- **On validation, the CNN-BiLSTM variants are within noise of each other.** Their differences are about the size of the spread between seeds of one configuration.
- **Validation does not rank everything the way the test set does.** The window-50 CNN-BiLSTM is second on validation but the worst deep model on FD001. The selection rule (lowest mean validation score) was fixed before the test results were seen, and was kept.
- **The gradient-boosting baseline is still the most accurate on test RMSE.** It uses scikit-learn's `HistGradientBoostingRegressor` on the last value, mean and slope of each sensor over the window, with the same splits and validation. It beats the LSTM by about 0.8 cycles of RMSE on FD001 and 1.3 on FD003, but on validation NASA it ranks below every network except one. It errs slightly late (bias +0.3 to +1.1), where the deep models err early (−0.5 to −5).

**Conventions matter when comparing with papers.** Many papers cap the *true* test RUL at 125 before scoring, which lowers RMSE by 1.5 to 2 cycles here. Both numbers are reported above. A run can also look better simply because its seed was lucky, which is why the study reports several seeds per configuration.

### Collapsed training runs, and the fix

In the first version of the study, 4 of 20 runs collapsed: all 3 plain-LSTM runs and 1 CNN-BiLSTM run. Within one epoch they settled on predicting the same RUL for every engine (RMSE about 43, no better than predicting the mean), and they never recovered.

The cause was the scale of the output. A fresh network predicts about 0, while the targets average about 83 cycles. Adam moves each weight by roughly the learning rate per step, so the output bias could climb only about 0.001 cycles per step. The fastest way to raise the output was to push the LSTM states to saturation instead. Within about 100 steps, most LSTM states sat at ±1 whatever the input, and saturated units pass no gradient.

Two changes fix it:

1. **Standardized output.** The network now predicts in units of the training targets' standard deviation, and the model maps that back to cycles: RUL = mean + std × output. The mean and standard deviation are stored in the checkpoint's model spec, not in its weights, so older checkpoints still load.
2. **A restart guard.** If the best model still predicts an almost constant RUL after 5 epochs, training restarts from fresh weights, at most twice (`collapse_check_epoch` and `max_restarts` in `config.yaml`).

After the fix, all 20 runs were trained again: none collapsed, and the guard never had to restart one. The CNN-BiLSTM configurations that had trained before moved only within noise. The first study's runs are kept in [results/archive/](results/archive/).

## Quickstart

Requires Python 3.11+ (tested on 3.13) and, for the web UI, Node 20.19+ or 22.12+. The CMAPSS data is included in `data/raw/`, and a trained model is included in `models/`, so you can run the apps without training.

```bash
git clone https://github.com/MokhtarBenJemaa/predictive-maintenance-rul.git
cd predictive-maintenance-rul

python -m venv venv
# Windows: .\venv\Scripts\activate      Mac/Linux: source venv/bin/activate
pip install -r requirements-dev.txt      # requirements.txt + pytest
```

### Use the shipped model

```bash
python app/api.py                        # Flask API on http://127.0.0.1:5000

# in a second terminal: React dashboard on http://localhost:5173 (proxies /api to the Flask server)
cd frontend && npm ci && npm run dev

# or, standalone: the Streamlit demo (no API needed)
streamlit run app/app.py
```

### Train and evaluate

```bash
python src/train.py                      # -> models/best_model.pth + models/scaler.pkl  (--seed, --out-dir, --config)
python src/evaluate.py                   # FD001 test set
python src/evaluate.py --dataset FD003
```

Training runs fine on a CPU; no GPU is needed.

### Reproduce the study

```bash
python src/baselines.py                  # gradient boosting + mean-RUL baselines -> results/baselines.csv
python src/experiments.py                # every configuration x seed -> runs/ and results/ (resumable)
python src/experiments.py --finalize     # copy the best run (chosen on validation) to models/, update config.yaml
```

The full study took several hours on a laptop CPU. It runs 3 trainings in parallel; set the number with `--workers`.

## Web dashboard and API

The React app in [frontend/](frontend/) has four pages. Every number on them comes from the API.

- **Dashboard:** status of all 100 FD001 test engines, the accuracy summary, and an alert list with CSV export.
- **Engine detail** (`#/engine/31`): predicted against true RUL over the engine's whole history, plus sensor trends.
- **Predict:** paste or upload recent cycles as CSV and get a prediction.
- **Reports:** test metrics, the benchmark table, error plots and the model architecture.

| Endpoint | Returns |
| :-- | :-- |
| `GET /api/health` | model architecture, features, window length, parameter count, thresholds |
| `POST /api/predict` | RUL, status and typical error for `{"cycles": [{feature: value, ...}, ...]}` (oldest first) |
| `GET /api/fleet` | prediction, true RUL and status for every test engine |
| `GET /api/engines/<unit>` | per-cycle prediction trajectory and sensor history of one engine |
| `GET /api/metrics` | test metrics, error histogram, scatter data, benchmark over seeds |

`/api/predict` needs the 17 features listed in `config.yaml` for each cycle; [aircraft_telemetry_template.csv](aircraft_telemetry_template.csv) is an empty template with those columns. Send at least 40 cycles. With fewer, the history is padded by repeating its first cycle, and the response includes a warning. A single cycle is accepted, but its prediction is much less accurate.

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d '{"cycles": [{"setting_1": -0.0007, "setting_2": -0.0004, "sensor_2": 641.82, ...}, ...]}'
```

## How it works

### Data

- **Training data:** CMAPSS FD001 and FD003, which share one operating condition. The engines are split 80/20 **by engine**, so no engine contributes to both training and validation.
- **Features:** 17 inputs (2 operating settings and 15 sensors). Sensors that never change are dropped.
- **Scaling:** min-max scaling, fitted on the training engines only. The scaler is saved next to the model, and every inference path reuses it; it is never re-fitted.
- **Target:** the RUL label is piecewise-linear and capped at 125 cycles, because early in an engine's life its sensors show no degradation to learn from.
- **Input windows:** the model reads the last 40 cycles. Windows never cross from one engine into another. At prediction time, a history shorter than 40 cycles is padded by repeating its first cycle. Padding with zeros would look like a failure signature to the model.

### Model

The shipped model is a 2-layer LSTM (64 units) whose last hidden state goes through one dense layer, 54,593 parameters in all. The network works in standardized units, and its output is mapped back to cycles with the training targets' mean and standard deviation (RUL = 83.1 + 41.9 × output for the shipped model). The alternative `model_type: "cnn_lstm"` puts a `Conv1d` (32 channels, kernel 3), ReLU and max-pooling in front of a bidirectional LSTM, followed by dense layers (2 × hidden → 32 → 1).

Each checkpoint stores its own architecture, output scaling, features and window length, and loading is strict. A checkpoint that does not match the code fails loudly instead of silently predicting nonsense.

### Loss and metrics

The model is trained directly on the **NASA scoring function**, which penalizes late predictions more than early ones. Overestimating an engine's remaining life risks a failure in service, whereas underestimating it only brings maintenance forward. With $d_i = \text{predicted}_i - \text{true}_i$:

$$\text{Score} = \sum_{d_i < 0} \left( e^{-d_i/13} - 1 \right) + \sum_{d_i \ge 0} \left( e^{d_i/10} - 1 \right)$$

During training, errors are clamped to ±100 to avoid numerical overflow. The reported scores are unclamped. RMSE and MAE are reported alongside the NASA score.

### Validation that looks like the test set

The test set scores each engine at a random point in its life, not at failure. Validation therefore does the same: each validation engine is cut at 10 random points, and only the window ending at each cut is scored. The validation score drives the learning-rate schedule (`ReduceLROnPlateau`), early stopping (patience 15) and model selection. The test sets are used only for reporting.

## Project structure

```text
├── data/raw/                 NASA CMAPSS files (FD001–FD004)
├── models/                   shipped checkpoint (best_model.pth) and its scaler (scaler.pkl)
├── results/                  study outputs: experiments.csv, baselines.csv, summary.md, selected_model.json, archive/
├── src/
│   ├── preprocessing.py      loading, RUL labels, scaling, sliding windows
│   ├── dataset.py            PyTorch Dataset
│   ├── models.py             LSTM and CNN-BiLSTM with standardized output, build_model()
│   ├── train.py              training pipeline (split by engine, NASA loss, test-like validation, restart guard)
│   ├── inference.py          Predictor: the single inference path used by evaluation, API and apps
│   ├── metrics.py            NASA score, RMSE, MAE, bias, ...
│   ├── evaluate.py           holdout test-set scoring
│   ├── baselines.py          gradient-boosting and mean-RUL baselines
│   └── experiments.py        seed and hyper-parameter study
├── app/
│   ├── api.py                Flask API (/api/...)
│   └── app.py                Streamlit demo
├── frontend/                 React + Vite dashboard (see frontend/README.md)
├── tests/                    pytest: preprocessing, inference, model accuracy, API, apps, training
├── config.yaml               data, model and training settings
└── .github/workflows/ci.yml  CI: Python tests + frontend lint/test/build
```

## Tests and CI

```bash
python -m pytest -q                              # 36 tests
cd frontend && npm run lint && npm test && npm run build
```

The Python tests include an accuracy guard on the shipped model: FD001 and FD003 must stay under RMSE 16.5, MAE 12.5 and NASA 500. They also check that predictions are deterministic, that a checkpoint from a different architecture is rejected, that a collapsed run is restarted, and that the API's per-engine trajectories end at the same prediction as the fleet view. GitHub Actions runs both suites on every push.

## Configuration

All settings live in [config.yaml](config.yaml):

- the feature list and window length (`sequence_length`);
- the RUL cap (`rul_max_cap`);
- the datasets (`dataset_name`, `extra_datasets`);
- the model (`model_type`, `hidden_size`, `num_layers`);
- training (`batch_size`, `learning_rate`, `epochs`, `dropout_rate`, `early_stopping_patience`, `val_cuts_per_engine`, `collapse_check_epoch`, `max_restarts`);
- the seed.

Inference does not depend on `config.yaml`: the architecture is read from the checkpoint itself.

## Roadmap

- [x] CMAPSS loading, sliding windows, NASA-score loss
- [x] LSTM and CNN-BiLSTM trained on FD001 + FD003
- [x] One shared inference path; self-describing, strictly loaded checkpoints
- [x] Test-like validation, multi-seed study, baselines
- [x] Flask API, React dashboard, Streamlit demo
- [x] Python and frontend tests in CI
- [x] Stable training: standardized output and a restart guard for collapsed runs
- [ ] FD002 / FD004: six operating conditions, which need per-condition normalization
- [ ] Prediction intervals (ensembles or quantile loss) instead of a single "typical error"
- [ ] Transformer model, compared against the same baselines (the bar: gradient boosting's 13.7 RMSE on FD001)
- [ ] Docker image and ONNX export for deployment

## License

MIT, see [LICENSE](LICENSE).
