# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

The virtual environment is in `venv/` (Python 3.13). Paths inside the code are absolute, so scripts work from any folder; the examples run from the project root.

```bash
python src/train.py                    # train -> models/best_model.pth + models/scaler.pkl  (--seed, --out-dir, --config)
python src/evaluate.py                 # score on the holdout test set (--dataset FD003, --model, --scaler)
python src/experiments.py              # seed + hyper-parameter study -> results/ (resumable); --finalize ships the best run
python src/baselines.py                # gradient-boosting / mean-RUL baselines -> results/baselines.csv
python -m pytest -q                    # Python tests (tests/), ~2 min on CPU

python app/api.py                      # Flask API on http://127.0.0.1:5000 (/api/...)
streamlit run app/app.py               # Streamlit demo
cd frontend && npm run dev             # React UI on :5173, proxies /api to the Flask server
cd frontend && npm run lint && npm test && npm run build
```

CI (`.github/workflows/ci.yml`) runs pytest and the frontend lint/test/build on every push.

## Architecture

Predicts **Remaining Useful Life (RUL)** of turbofan engines from NASA CMAPSS sensor data.

```
data/raw/train_FD00X.txt → preprocessing.py → train.py → models/best_model.pth + scaler.pkl
data/raw/test_FD00X.txt + RUL_FD00X.txt → evaluate.py / app/api.py / app/app.py (all via inference.Predictor)
```

- **`src/preprocessing.py`**: loads CMAPSS files (`DATA_DIR` is absolute), `add_rul()` (piecewise-linear, capped at `rul_max_cap`), `normalize_features()` (MinMaxScaler fit on train only), `create_sequences()` (sliding windows per engine, never across engines), `load_and_combine_datasets()` (offsets unit ids of extra datasets).
- **`src/models.py`**: `LSTMModel`, `CNNLSTMModel` (Conv1d → ReLU → MaxPool ÷2 → BiLSTM → dropout → FC 32 → FC 1), and `build_model(**spec)`. Both output `output_offset + output_scale * net(x)`: the network works in standardized RUL units.
- **`src/inference.py`**: the single source of inference truth. `Predictor` loads a checkpoint + its scaler, rebuilds the architecture from the checkpoint's `model_spec`, loads weights strictly, and predicts per window / per engine / per cycle (trajectory). `build_window()` pads short histories by repeating the first cycle.
- **`src/train.py`**: `train_pipeline(config, out_dir, seed)`; 80/20 split by engine; `NASAScore` loss; `ReduceLROnPlateau`; early stopping; validation on *test-like* windows (`make_test_like_windows`: random cut points per validation engine); collapse guard (`predictions_collapsed`: if the best model's validation predictions are near-constant after `collapse_check_epoch` epochs, restart from fresh weights, up to `max_restarts`); checkpoint stores `model_spec` (incl. `output_offset`/`output_scale` = training-target mean/std), `features`, `sequence_length`, `seed`, `restarts`.
- **`src/evaluate.py`**: `evaluate_predictor(predictor, dataset)` → per-engine predictions + official and capped-truth metrics (`src/metrics.py`).
- **`src/experiments.py` / `src/baselines.py`**: study writes `results/experiments.csv`, `results/summary.md`, `results/selected_model.json`; runs go to `runs/` (gitignored). `results/archive/` keeps the study from before output scaling (4 of its 20 runs collapsed).
- **`app/api.py`**: Flask app factory `create_app()`; `/api/health`, `POST /api/predict` (`{"cycles": [...]}`), `/api/fleet`, `/api/engines/<unit>`, `/api/metrics`.
- **`frontend/`**: React + Vite app; all data from the API (`src/api.js` `useApi`), hash routing (`#/engine/31`), charts in `components/charts.jsx`.

## Rules that keep the pipeline honest

- Never re-fit a scaler at inference time; always go through `inference.Predictor`.
- Architecture changes require retraining; checkpoints describe themselves, and loading is strict.
- Choose models on validation only (`experiments.py` does this); the test set is for reporting.
- Train/val split is by engine unit; the scaler is fit on training engines only.
- Short histories are padded by repeating the first cycle, not zeros (zeros look like a failure signature to the model).
- `NASAScore` (training loss) clamps errors to ±100 to avoid overflow; reported NASA scores use the unclamped `metrics.nasa_score`.
- Keep the output scaling (`output_offset`/`output_scale` in `model_spec`, plain floats, not weights). Without it the net starts near 0 while targets average ~80, saturates its LSTM states to reach that scale, and can freeze on a constant prediction. Checkpoints without these keys load with defaults 0/1.
- Do not add "Co-Authored-By: Claude" or other Claude attribution to commits or PRs in this repo.
