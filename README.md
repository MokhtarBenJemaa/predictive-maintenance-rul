# Predictive Maintenance: Remaining Useful Life of Turbofan Engines

> Predict how many flight cycles an aircraft engine has left before failure, from its sensor history (NASA CMAPSS, all four sub-datasets).

[![CI](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/MokhtarBenJemaa/predictive-maintenance-rul/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=61DAFB)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** <https://mokhtarbenjemaa.github.io/predictive-maintenance-rul/>: estimate an engine's remaining life from its sensor history, computed in your browser, and see how accurate the model is on NASA's test engines (see [Live demo](#live-demo) for what it can and cannot do).

![Predict page: the last 40 cycles of a test engine near failure give an estimate of 7 cycles, 80% range 7 to 15; NASA's answer is 8](images/predict.png)

*The Predict page: the last 40 cycles of FD001 test engine 68, estimated in the browser. 7 cycles left (80% range 7–15), so plan the overhaul now; NASA's answer file says 8.*

![Accuracy page on the FD002 test set: estimate against answer for all 259 engines, and engine 65's estimate after each of its 367 cycles against its actual remaining life](images/accuracy.png)

*The Accuracy page on FD002, whose engines switch between six flight conditions. Left: the estimate against NASA's answer for each of the 259 test engines (orange: the answer falls outside the 80% range). Right: what the model would have said after each of engine 65's 367 recorded cycles. Early in life the estimate stays just under 125, the training label cap, because the sensors show no wear yet; near failure it follows the actual remaining life. Final estimate: 10 cycles (range 10–19); actual: 11.*

**Predictive maintenance** means servicing equipment just before it would fail, rather than on a fixed schedule or after a breakdown. This project estimates the **Remaining Useful Life (RUL)** of a turbofan engine, the number of operating cycles left before failure. It reads the engine's recent sensor readings (temperatures, pressures, fan speeds) and runs them through an ensemble of five Transformer networks. Each prediction comes with an 80% range, calibrated on engines kept aside for that purpose.

One model covers all four CMAPSS sub-datasets. FD002 and FD004 switch between six flight conditions, so each sensor is normalized within its operating condition before the model sees it.

The project includes:

- a reproducible training pipeline that runs on a CPU or a GPU;
- a seed and hyper-parameter study (LSTM, CNN-BiLSTM and Transformer) with simple baselines;
- the deployed ensemble with its calibrated, engine-dependent RUL range;
- a Flask API and a React web app, also online as a static demo where the model runs in the browser;
- tests that guard the model's accuracy in CI.

## Results

Scored with `python src/evaluate.py` on the official holdout test sets. Each test engine gets one prediction, made at its last recorded cycle.

**Deployed model:** five Transformer networks (the design chosen by the study below; seeds 42 to 46), averaged. Built by [src/ensemble.py](src/ensemble.py).

| Test set | Engines | RMSE | RMSE, true RUL capped at 125 | MAE | NASA score | Bias | Within ±10 cycles | True RUL inside the 80% range |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| FD001 | 100 | 13.06 | 11.86 | 8.95 | 265 | −2.8 | 68% | 82% |
| FD002 | 259 | 25.40 | 12.45 | 16.43 | 5,827 | −10.8 | 54% | 82% |
| FD003 | 100 | 13.82 | 12.23 | 10.25 | 289 | −1.7 | 63% | 78% |
| FD004 | 248 | 26.00 | 12.80 | 17.91 | 4,570 | −11.4 | 49% | 86% |

**Why FD002 and FD004 look twice as bad:** many of their test engines are early in life. 22% of FD002's test engines and 27% of FD004's have a true RUL above 125 (up to 195), against 11% and 15% in FD001 and FD003. Training labels stop at 125, because early in life the sensors show no wear to learn from, so the model reports about 125 for those engines. Scored against the official answers, each of them counts as an error of tens of cycles. With the true RUL capped at 125, as many papers do, all four sets score between 11.9 and 12.8. The same effect explains most of the bias. With the true RUL capped, the bias is −1.7, −3.3, −0.1 and −2.7 cycles.

A negative bias means the model predicts failure a little early. That is the safe direction, and it is what the training loss encourages.

### Seed and hyper-parameter study

Every configuration was trained on the same engines of all four datasets, with 3 seeds (5 for the leading one), and is reported as mean ± standard deviation. The model was chosen **on validation only**. The test columns were not used for choosing. Full table: [results/summary.md](results/summary.md). Raw runs: [results/experiments.csv](results/experiments.csv).

| Configuration | Seeds | Validation NASA per window ↓ | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
| :-- | --: | --: | --: | --: | --: | --: |
| Transformer, window 40, width 128 **(the ensemble's networks)** | 5 | 2.47 ± 0.10 | 13.53 ± 0.37 | 25.79 ± 0.51 | 14.31 ± 0.57 | 26.49 ± 0.82 |
| Transformer, window 40, width 64 | 3 | 2.55 ± 0.19 | 13.41 ± 0.19 | 25.85 ± 0.86 | 14.13 ± 0.62 | 25.59 ± 0.26 |
| LSTM, window 40, hidden 128 | 3 | 2.72 ± 0.02 | 14.23 ± 0.79 | 27.36 ± 0.59 | 15.80 ± 0.91 | 27.57 ± 0.31 |
| Gradient boosting on window summaries (baseline) | 3 | 2.73 ± 0.06 | 13.02 ± 0.25 | 24.83 ± 0.13 | 12.95 ± 0.16 | 27.19 ± 0.04 |
| LSTM, window 40, hidden 64 | 3 | 2.81 ± 0.18 | 13.92 ± 0.33 | 26.90 ± 0.21 | 15.08 ± 1.29 | 27.35 ± 0.71 |
| CNN-BiLSTM, window 40, hidden 64 | 3 | 3.00 ± 0.04 | 14.50 ± 0.23 | 26.84 ± 0.59 | 15.53 ± 0.74 | 28.21 ± 0.20 |
| LSTM, window 30, hidden 64 | 3 | 3.15 ± 0.10 | 14.11 ± 0.34 | 27.86 ± 0.58 | 14.21 ± 0.21 | 27.65 ± 0.43 |
| Predict the mean RUL (baseline) | 3 | 215 | 42.1 | 53.8 | 42.0 | 54.7 |

What the study shows:

- **The Transformers win.** Both sizes beat every recurrent network on validation and on FD001, FD002 and FD004; on FD003 the window-30 LSTM (14.21) sits between them. The larger one was chosen on validation (2.47 against 2.55), but the two are within noise of each other: on the test sets the smaller one is as good or slightly better.
- **Gradient boosting is a strong baseline once sensors are normalized per condition.** It uses scikit-learn's `HistGradientBoostingRegressor` on the last value, mean and slope of each sensor over the window. It has the lowest test RMSE on FD001 to FD003 and beats every recurrent network on FD004, but ranks below both Transformers on validation and on FD004.
- **The LSTMs and the CNN-BiLSTM trail the Transformers by up to 2 cycles of RMSE**, most on FD002 and FD004, and a 30-cycle window does worse than 40 on validation.

**Conventions matter when comparing with papers.** Many papers cap the *true* test RUL at 125 before scoring, which roughly halves RMSE on FD002 and FD004 here. Both numbers are in [results/experiments.csv](results/experiments.csv). Many papers also train one model per sub-dataset. A run can also look better simply because its seed was lucky, which is why the study reports several seeds per configuration.

### What the ensemble adds

"One network" is the average score of the five networks, each scored on its own. Full numbers: [results/ensemble.json](results/ensemble.json).

| Model | Validation NASA per window ↓ | Validation RMSE | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
| :-- | --: | --: | --: | --: | --: | --: |
| One network | 2.47 | 12.76 | 13.53 | 25.79 | 14.31 | 26.49 |
| Gradient boosting | 2.77 | 13.20 | 12.75 | 24.97 | 12.90 | 27.19 |
| **Average of the 5 networks (deployed)** | **2.09** | **12.05** | 13.06 | 25.40 | 13.82 | **26.00** |

- **Averaging five networks helps on every set.** It cuts the validation NASA score by 15% and test RMSE by 0.4 to 0.5 cycles.
- **Gradient boosting was tried and got weight 0.** The weight between the networks' average and boosting was chosen on the calibration engines (see below), and the score improved steadily as boosting's share fell to zero: from 4.88 with boosting alone to 3.19 with the networks alone. On the test sets, boosting alone has a lower RMSE on FD001 to FD003. That is a reminder that a choice made on held-out engines does not always carry over to the test set. The selection rule was fixed in advance and kept.

### One model for four datasets: what it cost on FD001 and FD003

The previous version was trained on FD001 and FD003 only (5 LSTMs blended with gradient boosting; results kept in [results/archive/fd001_fd003/](results/archive/fd001_fd003/)). Covering all four datasets with one model kept FD001 about the same and cost FD003 about 1.3 cycles:

| Test set | FD001+FD003 model | One model for all four |
| :-- | --: | --: |
| FD001 RMSE (capped) | 13.38 (11.86) | 13.06 (11.86) |
| FD003 RMSE (capped) | 12.54 (10.62) | 13.82 (12.23) |

### The 125-cycle label cap: a trade-off, not a free gain

Most of the FD002/FD004 error comes from engines with more than 125 cycles left, because training labels stop at 125.
[src/cap_study.py](src/cap_study.py) trained the chosen Transformer with labels capped at 150 and 175 (3 seeds each)
and scored every run on the same validation engines **against their true remaining life**. Validation engines were
cut where they had at most 200 cycles left, a planning horizon close to the longest true RUL in the test answers
(195). The networks here are scored one at a time (mean of 3 seeds), so the 125 row is a little worse than the
deployed ensemble's results above. Results: [results/cap_study.md](results/cap_study.md).

| Label cap | Validation RMSE | … engines with ≤ 125 cycles left | … with > 125 left | Test RMSE FD001 / FD002 / FD003 / FD004 | Test RMSE, true RUL capped at 125 |
| --: | --: | --: | --: | :-- | :-- |
| **125 (the deployed cap)** | 27.9 | **13.5** | 47.0 | **13.6** / 26.1 / **14.0** / 26.6 | **12.4 / 13.3 / 12.4 / 13.6** |
| 150 | 23.8 | 15.7 | 36.5 | 15.3 / **23.2** / 16.6 / **22.5** | 15.1 / 14.4 / 16.6 / 16.1 |
| 175 | **23.6** | 17.6 | **33.9** | 17.7 / 23.3 / 19.8 / 22.4 | 17.6 / 16.5 / 20.0 / 18.9 |

A higher cap cuts the error on long-lived engines by about a quarter, and with it the official FD002/FD004 scores by 3
to 4 cycles. But it makes predictions near failure worse (13.5 → 15.7 → 17.6), and every FD001/FD003 score worse.
**The deployed model keeps the 125 cap**: maintenance decisions are made near failure, where it is clearly the most
precise, while the higher caps mainly improve predictions for engines that are healthy anyway. (By the study's own
overall measure, 175 and 150 are tied, within noise, and both beat 125.)

### The RUL range

Every prediction comes with a range that should contain the true RUL for about 80% of engines. It is calibrated on the **calibration engines**: 10% of each dataset's engines (71 in all), kept out of training, early stopping and model choice. Each is cut at 50 random points (3,550 cases).

1. Cases are grouped by predicted RUL (below 25, 25–50, 50–75, 75–100 and 100+ cycles) and by how much the five networks disagree (the standard deviation of their predictions, split into thirds: low, medium, high).
2. In each group, the range runs from the 10th to the 90th percentile of the errors. The errors are measured against the **true** remaining life, not the training label capped at 125, because that is what the official answers use. A range always contains its own prediction.
3. The 100+ band has **no upper end**. An engine that still looks healthy might have 130 cycles left or 300, and the model cannot tell which. Its range reads "at least N cycles".

**On the test sets, the true RUL fell inside the range for 82%, 82%, 78% and 86% of engines** (FD001 to FD004). About 38% of engines got an open-ended range. The others had ranges 26 to 33 cycles wide on average.

Does making the range depend on the networks' disagreement help? On all 707 test engines, compared with a range that depends only on the predicted RUL:

| Networks disagree | Engines | Inside the range | Width (cycles) | Predicted RUL only: inside | Predicted RUL only: width |
| :-- | --: | --: | --: | --: | --: |
| Low | 216 | 78% | 16 | 85% | 17 |
| Medium | 244 | 85% | 24 | 86% | 28 |
| High | 247 | 85% | 46 | 80% | 42 |

The range adapts as intended: narrower where the networks agree, wider where they do not, and the high-disagreement engines are no longer under-covered (85% instead of 80%). The cost is the low-disagreement group, now slightly under-covered (78%). The gain is real but modest.

Limits:

- Some groups rest on few calibration cases (30 in the smallest), so their limits are noisy. For example, at a prediction of 60 cycles the low-disagreement range (55–86) is wider than the medium one (51–77).
- "80%" holds on average over many engines, not for each one. With 100 to 259 engines per test set, the measured coverage alone varies by 2.5 to 4 points.

### Training on the GPU

The networks train on a laptop GPU (an NVIDIA RTX 2050 with 4 GB). For the LSTM, one epoch on all four datasets took 83 s on 8 CPU cores and 17 s on the GPU. The GPU was limited by fixed costs per step, not by the size of the batch, so two changes made it faster:

- the training windows stay on the GPU and are shuffled there, instead of being fed 64 at a time from Python;
- the batch size went from 64 to 128 (half the steps for the same data), bringing an LSTM epoch to about 6 s.

Running two trainings at once uses the GPU better. Three did not: Windows gives each process the GPU in turns, and the LSTM runs, with their many small steps, slowed from 20 s to over 3 minutes per epoch. The study now runs two at a time. All 20 runs took about 2.5 hours, an hour of which was lost to that slowdown.

### Collapsed training runs, and the fix

In an earlier study, 4 of 20 runs collapsed: within one epoch they settled on predicting the same RUL for every engine (RMSE about 43, no better than predicting the mean), and they never recovered.

The cause was the scale of the output. A fresh network predicts about 0, while the targets average about 83 cycles. Adam moves each weight by roughly the learning rate per step, so the output bias could climb only about 0.001 cycles per step. The fastest way to raise the output was to push the LSTM states to saturation instead, and saturated units pass no gradient.

Two changes fix it:

1. **Standardized output.** The network predicts in units of the training targets' standard deviation, and the model maps that back to cycles: RUL = mean + std × output. The mean and standard deviation are stored in the checkpoint's model spec, not in its weights.
2. **A restart guard.** If the best model still predicts an almost constant RUL after 5 epochs, training restarts from fresh weights, at most twice (`collapse_check_epoch` and `max_restarts` in `config.yaml`).

Since then no run has collapsed, in either study. The runs from before the fix are kept in [results/archive/](results/archive/).

## Live demo

<https://mokhtarbenjemaa.github.io/predictive-maintenance-rul/> serves the React app as a static site, with two pages:

- **Predict** (the home page): load one of two sample engines or your own CSV, and get the remaining life with its 80% range and what to do about it. The samples are the last 40 cycles of two FD001 test engines, one healthy and one near failure (also in [examples/](examples/)), so the page can check the estimate against NASA's answer. They were picked as clear cases, and both answers fall inside their range; the Accuracy page shows every test engine, misses included.
- **Accuracy:** the deployed model on each of the four test sets (FD001 to FD004): headline figures, the estimate against the answer for every engine, any engine's estimate cycle by cycle, and the details behind them (all engines as a table, early against late errors, the ensemble, the range, the design study).

GitHub Pages has no server, so the Accuracy page reads JSON files that [app/export_static.py](app/export_static.py) wrote from the real API: every prediction, range and chart on it is the deployed model's real output.

The **Predict** page needs no server either: the model runs in your browser. [src/onnx_export.py](src/onnx_export.py) exports the deployed model's whole prediction path into one ONNX file: the per-condition normalization, the 40-cycle window, the five networks, their average and the range table. It is built from the Python objects, not rewritten by hand, and the browser runs it with onnxruntime-web ([frontend/src/browserModel.js](frontend/src/browserModel.js) only checks the request and formats the answer like the API). On every test engine, given its full history, its first 7 cycles or a single cycle, it returns the same RUL and range as the Python model (largest difference 0.00003 cycles). The first prediction downloads the model (6 MB) and the ONNX runtime, so it takes a few seconds; the next ones take a fraction of a second.

## Quickstart

Requires Python 3.11+ (tested on 3.13) and, for the web UI, Node 20.19+ or 22.12+. The CMAPSS data is included in `data/raw/`, and the trained ensemble is included in `models/ensemble/`, so you can run the apps without training.

```bash
git clone https://github.com/MokhtarBenJemaa/predictive-maintenance-rul.git
cd predictive-maintenance-rul

python -m venv venv
# Windows: .\venv\Scripts\activate      Mac/Linux: source venv/bin/activate
# Linux only: install the CPU build of PyTorch first, or pip fetches the much larger CUDA build
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt      # requirements.txt + pytest + the ONNX export tools

# optional, to train on an NVIDIA GPU: the CUDA build of the same PyTorch version
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
```

### Use the deployed model

```bash
python app/api.py                        # Flask API on http://127.0.0.1:5000

# in a second terminal: the React app on http://localhost:5173 (proxies /api to the Flask server)
cd frontend && npm ci && npm run dev
```

### Train and evaluate

```bash
python src/train.py                      # one network -> models/best_model.pth + models/scaler.pkl  (--seed, --out-dir, --config)
python src/evaluate.py                   # the deployed model on the FD001 test set
python src/evaluate.py --dataset FD004
python src/evaluate.py --model models/best_model.pth   # one checkpoint instead (with the scaler next to it)
```

Training uses the GPU when PyTorch can see one, and otherwise the CPU. Inference always runs on the CPU.

### Reproduce the study and the ensemble

```bash
python src/baselines.py                  # gradient boosting + mean-RUL baselines -> results/baselines.csv
python src/experiments.py                # every configuration x seed -> runs/ and results/ (resumable)
python src/experiments.py --finalize     # copy the best run (chosen on validation) to models/, update config.yaml
python src/ensemble.py --build-only      # the chosen configuration's 5 runs -> models/ensemble/ + results/ensemble.json
```

The study runs 2 trainings at a time on a GPU and 3 on a CPU; set the number with `--workers`. It trains 5 seeds of the configuration that wins on validation, and those five runs become the ensemble's networks: `ensemble.py` only calibrates the blend and the range (a few minutes). Without `--build-only`, it first trains any missing run.

## Web app and API

The React app in [frontend/](frontend/) has two pages. Every number on them comes from the API.

- **Predict** (`#/`): two sample engines, or upload, paste or drop your own CSV. The answer: the remaining life, its 80% range on a scale from critical to healthy, and a maintenance recommendation based on the low end of the range. For a sample, it also shows NASA's answer and whether it falls inside the range. On the live demo the estimate is computed in the browser.
- **Accuracy** (`#/accuracy/65?ds=FD002`): one test set at a time (FD001 to FD004). Headline figures (typical error, range coverage, estimates within 10 cycles, RMSE), the estimate against the answer for every engine (click a dot to open that engine), and the chosen engine's estimate after each recorded cycle, with its range. Below, in collapsible sections: all engines as a table, the error histogram, the ensemble against its parts, how well the range holds, the design study and how the model works. Links to the old pages (`#/dashboard`, `#/engine/31`, `#/reports`) open here.

| Endpoint | Returns |
| :-- | :-- |
| `GET /api/health` | model architecture, ensemble description, input columns, window length, parameter count, thresholds, available test sets |
| `POST /api/predict` | RUL, range, status and typical error for `{"cycles": [{column: value, ...}, ...]}` (oldest first) |
| `GET /api/fleet?dataset=FD002` | prediction, range, true RUL and status for every engine of a test set |
| `GET /api/engines/<unit>?dataset=FD002` | per-cycle prediction trajectory (with range), raw and normalized sensor history of one engine |
| `GET /api/metrics?dataset=FD002` | test metrics, range coverage, error histogram, scatter data, ensemble comparison, benchmark over seeds |

`dataset` defaults to FD001. The range comes as `rul_low` and `rul_high`; `rul_high` is `null` when the range has no upper end.

`/api/predict` needs 17 columns for each cycle: the 3 operating settings (`setting_1` to `setting_3`, which identify the flight condition) and the 14 sensors listed in `config.yaml`. [aircraft_telemetry_template.csv](aircraft_telemetry_template.csv) is an empty template with those columns, and [examples/](examples/) has two filled-in files of 40 cycles (a healthy engine and one near failure). Send at least 40 cycles. With fewer, the history is padded by repeating its first cycle, and the response includes a warning. A single cycle is accepted, but its prediction is much less accurate.

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
     -d '{"cycles": [{"setting_1": -0.0007, "setting_2": -0.0004, "setting_3": 100, "sensor_2": 641.82, ...}, ...]}'
```

## How it works

### Data

- **Training data:** all four CMAPSS sub-datasets (709 engines run to failure). FD001 and FD003 fly one operating condition (sea level); FD002 and FD004 switch between six. FD003 and FD004 have two fault modes instead of one.
- **Split by engine, within each dataset:** 80% of each dataset's engines for training, 10% for validation (early stopping and model choice) and 10% for calibration (the ensemble's blend weight and range). No engine contributes to two of these.
- **Normalization per operating condition:** the six conditions are found from the three settings (altitude, Mach number, throttle), which sit on exact values plus tiny noise. Each sensor is then centered and scaled with its own mean and standard deviation in that condition, so a change of flight condition no longer looks like wear. A one-hot code of the condition is added. FD001 and FD003's sea-level condition is one of the six, so all four datasets share one scale. Everything is fitted on the training engines only, saved next to the model, and reused by every inference path.
- **Inputs:** 14 sensors (the 7 others are flat within a condition) plus the 6-value condition code: 20 channels per cycle.
- **Target:** the RUL label is piecewise-linear and capped at 125 cycles, because early in an engine's life its sensors show no degradation to learn from.
- **Input windows:** the model reads the last 40 cycles. Windows never cross from one engine into another. At prediction time, a history shorter than 40 cycles is padded by repeating its first cycle. Padding with zeros would look like a failure signature to the model.

### Model

Each network is a Transformer encoder. A linear layer maps each cycle's 20 inputs to 128 values, sinusoidal position codes give the order of the cycles, and 2 pre-norm encoder layers with 4 attention heads process the window. The output layer reads the last cycle's state and the average over the window: 268,161 parameters per network, 1,340,805 for the five. The network works in standardized units, and its output is mapped back to cycles with the training targets' mean and standard deviation (RUL = 82.4 + 41.9 × output).

`model_type` can also be `"lstm"` (a 2-layer LSTM) or `"cnn_lstm"` (a 1-D convolution and max-pooling in front of a bidirectional LSTM). Each checkpoint stores its own architecture, output scaling, input columns and window length, and loading is strict: a checkpoint that does not match the code fails loudly instead of silently predicting nonsense.

### Loss and metrics

The model is trained directly on the **NASA scoring function**, which penalizes late predictions more than early ones. Overestimating an engine's remaining life risks a failure in service, whereas underestimating it only brings maintenance forward. With $d_i = \text{predicted}_i - \text{true}_i$:

$$\text{Score} = \sum_{d_i < 0} \left( e^{-d_i/13} - 1 \right) + \sum_{d_i \ge 0} \left( e^{d_i/10} - 1 \right)$$

During training, errors are clamped to ±100 to avoid numerical overflow. The reported scores are unclamped. RMSE and MAE are reported alongside the NASA score.

### Validation that looks like the test set

The test set scores each engine at a random point in its life, not at failure. Validation therefore does the same: each validation engine is cut at 20 random points (never before cycle 19, the length of the shortest test engine), and only the window ending at each cut is scored. The validation score drives the learning-rate schedule (`ReduceLROnPlateau`), early stopping (patience 15) and model selection. The test sets are used only for reporting.

## Project structure

```text
├── data/raw/                 NASA CMAPSS files (FD001–FD004)
├── models/                   single best network (best_model.pth, scaler.pkl); ensemble/ is the deployed model
├── results/                  study outputs: experiments.csv, baselines.csv, summary.md, selected_model.json,
│                             ensemble.json; archive/ (the FD001+FD003 study and the one before output scaling)
├── src/
│   ├── cap_study.py          label cap study (125 vs 150 vs 175, scored against the true remaining life)
│   ├── preprocessing.py      loading, RUL labels, per-condition normalization, engine split, sliding windows
│   ├── models.py             LSTM, CNN-BiLSTM and Transformer with standardized output, build_model()
│   ├── train.py              shared data preparation and training (NASA loss, test-like validation, restart guard)
│   ├── inference.py          Predictor / EnsemblePredictor: the one inference path used by evaluation, API and apps
│   ├── metrics.py            NASA score, RMSE, MAE, bias, ...
│   ├── evaluate.py           holdout test-set scoring
│   ├── baselines.py          gradient-boosting and mean-RUL baselines
│   ├── experiments.py        seed and hyper-parameter study
│   ├── ensemble.py           builds the deployed ensemble and calibrates its range
│   └── onnx_export.py        the deployed model's prediction path as one ONNX file, for the browser
├── app/
│   ├── api.py                Flask API (/api/...)
│   └── export_static.py      writes the API's answers as JSON, and the ONNX model, for the static demo
├── frontend/                 React + Vite web app: Predict and Accuracy pages (see frontend/README.md)
├── examples/                 two 40-cycle sensor histories (FD001 test engines 55 and 68) to try the Predict page
├── images/                   README screenshots of the live demo
├── tests/                    pytest: preprocessing, inference, model accuracy, ensemble, API, training, browser model
├── config.yaml               data, model and training settings
└── .github/workflows/ci.yml  CI: Python tests + frontend lint/test/build
```

## Tests and CI

```bash
python -m pytest -q                              # 59 tests
cd frontend && npm run lint && npm test && npm run build   # 30 tests
```

The Python tests include accuracy guards on all four test sets, for the single network and for the ensemble, and the range must cover between 65% and 95% of each set's engines. They also check, among other things, that:

- the per-condition normalization finds the six conditions, maps FD001's sea level onto one of them, and uses training statistics only;
- the engine split is disjoint and keeps each dataset's proportions;
- predictions are deterministic, and a checkpoint from a different architecture is rejected;
- a collapsed run is restarted;
- the ensemble's prediction is exactly the average (or blend) of its parts, and every range contains its prediction;
- the API serves every test set, and its per-engine trajectories end at the same prediction as the fleet view;
- the browser model (ONNX) gives the same RUL and range as the Python ensemble, down to a single cycle of history.

GitHub Actions runs both suites on every push.

## Configuration

All settings live in [config.yaml](config.yaml):

- the sensors and the window length (`sequence_length`);
- the RUL cap (`rul_max_cap`);
- the datasets (`dataset_name`, also the one the apps show first, and `extra_datasets`);
- the model (`model_type`, `hidden_size`, `num_layers`; `heads` for the Transformer);
- training (`batch_size`, `learning_rate`, `epochs`, `dropout_rate`, `early_stopping_patience`, `collapse_check_epoch`, `max_restarts`);
- validation (`val_fraction`, `calibration_fraction`, `val_cuts_per_engine`, `val_min_cycles`);
- the seed.

Inference does not depend on `config.yaml`: the architecture is read from the checkpoint itself.

## Roadmap

- [x] CMAPSS loading, sliding windows, NASA-score loss
- [x] One shared inference path; self-describing, strictly loaded checkpoints
- [x] Test-like validation, multi-seed study, baselines
- [x] Flask API and React web app; Python and frontend tests in CI
- [x] Stable training: standardized output and a restart guard for collapsed runs
- [x] Ensemble with a calibrated 80% RUL range
- [x] All four sub-datasets in one model, with per-condition normalization
- [x] Transformer model, compared against the same baselines
- [x] Training on the GPU
- [x] Engine-dependent range (model disagreement)
- [x] Static online demo (GitHub Pages)
- [x] Label cap study (125 vs 150 vs 175): a trade-off; 125 kept
- [x] ONNX export: the online demo's Predict page runs the model in the browser
- [x] A simpler demo: Predict as the home page, with sample engines; one Accuracy page for the test-set results
- [ ] Docker image for the API
- [ ] A better range for engines the networks agree on (78% coverage instead of 80%)
- [ ] A two-stage model: the 125-cap ensemble near failure, a higher-cap model to estimate how long healthy engines last

## License

MIT, see [LICENSE](LICENSE).
