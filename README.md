# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

> Predict how many flight cycles an aircraft engine has left before failure, from its sensor history (NASA CMAPSS).

[![CI](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)
![License](https://img.shields.io/badge/license-MIT-green)

**Predictive maintenance** means servicing equipment just before it would fail, rather than on a fixed schedule or after a breakdown. This project estimates the **Remaining Useful Life (RUL)** of a turbofan engine, the number of operating cycles left before failure. It reads the engine's recent sensor readings (temperatures, pressures, fan speeds) and runs them through a CNN-BiLSTM model.

The project includes:

- a reproducible training pipeline;
- a seed and hyper-parameter study with simple baselines;
- a Flask API;
- a React dashboard and a Streamlit demo;
- tests that guard the model's accuracy in CI.

## Results

Scored with `python src/evaluate.py` on the official holdout test sets. Each of the 100 test engines gets one prediction, made at its last recorded cycle.

**Shipped model:** CNN-BiLSTM, window 40, hidden size 128. It is seed 44 of the chosen configuration.

| Test set | RMSE | MAE | NASA score | RMSE, true RUL capped at 125 | Bias | Within ±10 cycles |
| :-- | --: | --: | --: | --: | --: | --: |
| FD001 | 14.84 | 10.23 | 317 | 13.14 | −3.2 | 63% |
| FD003 | 13.66 | 9.81 | 270 | 11.72 | −1.9 | 65% |

A negative bias means the model predicts failure a little early. That is the safe direction, and it is what the training loss encourages.

### Seed and hyper-parameter study

Each configuration was trained with 3 seeds (5 for the leading one) and is reported as mean ± standard deviation. The model was chosen **on validation only**. The test columns were not used for choosing. Full table: [results/summary.md](results/summary.md). Raw runs: [results/experiments.csv](results/experiments.csv).

| Configuration | Seeds | Validation NASA / engine ↓ | FD001 RMSE | FD001 NASA | FD003 RMSE |
| :-- | --: | --: | --: | --: | --: |
| CNN-BiLSTM, window 40, hidden 128 **(shipped)** | 3 | 2.04 ± 0.05 | 14.83 ± 0.33 | 323 ± 14 | 13.90 ± 0.40 |
| CNN-BiLSTM, window 40, hidden 64 | 5 | 2.09 ± 0.35 | 14.59 ± 0.55 | 306 ± 23 | 14.05 ± 0.54 |
| CNN-BiLSTM, window 40, hidden 32 | 3 | 2.11 ± 0.16 | 14.91 ± 0.40 | 331 ± 13 | 14.82 ± 0.24 |
| CNN-BiLSTM, window 30, hidden 64 | 3 | 2.28 ± 0.20 | 14.84 ± 0.18 | 306 ± 17 | 14.77 ± 0.40 |
| Gradient boosting on window summaries (baseline) | 3 | 2.30 ± 0.33 | 13.67 ± 0.22 | 303 ± 32 | 12.85 ± 0.56 |
| CNN-BiLSTM, window 50, hidden 64 | 3 | 27.4 ± 44.3 | 24.5 ± 16.6 | 2672 ± 4079 | 24.1 ± 16.8 |
| Plain LSTM, window 40, hidden 64 | 3 | 74.4 ± 5.2 | 43.6 ± 0.4 | 7399 ± 65 | 43.4 ± 0.4 |
| Predict the mean RUL (baseline) | 3 | 265 ± 31 | 42.3 ± 0.1 | 23718 ± 746 | 42.1 ± 0.1 |

What the study shows:

- **The top four CNN-BiLSTM configurations are within noise of each other.** Their differences are smaller than the spread between seeds of the same configuration. The selection rule (lowest mean validation score) was fixed before the test results were seen, and was kept.
- **The gradient-boosting baseline is as accurate as the deep model on these two datasets.** It uses scikit-learn's `HistGradientBoostingRegressor` on the last value, mean and slope of each sensor over the window, with the same splits and validation. Its RMSE is about 1 cycle lower, and its NASA score is similar. It errs slightly late (bias +0.3 to +1.1), where the deep models err early (−2 to −4).
- **Training occasionally collapses.** All 3 plain-LSTM runs, and 1 of the 17 CNN-BiLSTM runs (window 50, seed 43), stopped improving within 1–4 epochs. They ended up predicting nearly the same RUL for every engine, which makes them no better than the mean baseline. Ranking configurations by the mean over seeds penalizes that instability.

**Conventions matter when comparing with papers.** Many papers cap the *true* test RUL at 125 before scoring, which lowers RMSE by 1.5 to 2 cycles here. Both numbers are reported above. A run can also look better simply because its seed was lucky, which is why the study reports several seeds per configuration.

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
- **Input windows:** the model reads the last 40 cycles. Windows never cross from one engine into another. At prediction time, a history shorter than 40 cycles is padded by repeating its first cycle. Padding with zeros would look like a failure signature to the convolution.

### Model

`Conv1d` (17 → 32 channels, kernel 3) → ReLU → MaxPool (halves the sequence) → 2-layer bidirectional LSTM (128 units per direction) → dropout → dense 256 → 32 → 1. That is 571k parameters. Each checkpoint stores its own architecture, features and window length, and loading is strict. A checkpoint that does not match the code fails loudly instead of silently predicting nonsense.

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
├── results/                  study outputs: experiments.csv, baselines.csv, summary.md, selected_model.json
├── src/
│   ├── preprocessing.py      loading, RUL labels, scaling, sliding windows
│   ├── dataset.py            PyTorch Dataset
│   ├── models.py             LSTM and CNN-BiLSTM, build_model()
│   ├── train.py              training pipeline (split by engine, NASA loss, test-like validation)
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
python -m pytest -q                              # 32 tests
cd frontend && npm run lint && npm test && npm run build
```

The Python tests include an accuracy guard on the shipped model: FD001 and FD003 must stay under RMSE 16.5, MAE 12.5 and NASA 500. They also check that predictions are deterministic, that a checkpoint from a different architecture is rejected, and that the API's per-engine trajectories end at the same prediction as the fleet view. GitHub Actions runs both suites on every push.

## Configuration

All settings live in [config.yaml](config.yaml):

- the feature list and window length (`sequence_length`);
- the RUL cap (`rul_max_cap`);
- the datasets (`dataset_name`, `extra_datasets`);
- the model (`model_type`, `hidden_size`, `num_layers`);
- training (`batch_size`, `learning_rate`, `epochs`, `dropout_rate`, `early_stopping_patience`, `val_cuts_per_engine`);
- the seed.

Inference does not depend on `config.yaml`: the architecture is read from the checkpoint itself.

## Roadmap

- [x] CMAPSS loading, sliding windows, NASA-score loss
- [x] CNN-BiLSTM trained on FD001 + FD003
- [x] One shared inference path; self-describing, strictly loaded checkpoints
- [x] Test-like validation, multi-seed study, baselines
- [x] Flask API, React dashboard, Streamlit demo
- [x] Python and frontend tests in CI
- [ ] Detect and restart collapsed training runs (see the study)
- [ ] FD002 / FD004: six operating conditions, which need per-condition normalization
- [ ] Prediction intervals (ensembles or quantile loss) instead of a single "typical error"
- [ ] Transformer model, compared against the same baselines
- [ ] Docker image and ONNX export for deployment

## License

MIT, see [LICENSE](LICENSE).
