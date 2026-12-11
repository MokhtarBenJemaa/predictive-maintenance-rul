"""
Non-deep-learning baselines, evaluated exactly like the neural models (same engine split, same
scaler, same test-like validation, same holdout test protocol). A deep model is only worth its
complexity if it beats these.

    python src/baselines.py      # writes results/baselines.csv (replacing it)
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from inference import ROOT, build_window, window_summary
from metrics import rul_metrics
from train import load_config, prepare_data
from evaluate import load_test_set

RESULTS_DIR = os.path.join(ROOT, "results")
SEEDS = [42, 43, 44]  # gradient-boosting seeds; the engine split is the study's (config system.seed)
TEST_SETS = ["FD001", "FD002", "FD003", "FD004"]


def test_windows(scaler, features, seq_len, dataset):
    test_df, true_rul = load_test_set(dataset)
    scaled = scaler.transform(test_df[features])
    units = test_df["unit"].to_numpy()
    order = pd.unique(units)
    X = np.stack([build_window(scaled[units == u], seq_len) for u in order])
    return X, true_rul[order.astype(int) - 1]


def run_baselines(seed, config, data):
    seq_len, cap = config["data"]["sequence_length"], config["data"]["rul_max_cap"]
    scaler, features = data["scaler"], data["raw_cols"]
    X_train, y_train, X_val, y_val = data["X_train"], data["y_train"], data["X_val"], data["y_val"]

    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed)
    gbm.fit(window_summary(X_train), y_train)
    mean_rul = float(np.mean(y_train))
    models = {
        "baseline_gbm": lambda X: gbm.predict(window_summary(X)),
        "baseline_mean_rul": lambda X: np.full(len(X), mean_rul),  # "is the model better than guessing?"
    }

    rows = []
    for name, predict in models.items():
        val = rul_metrics(predict(X_val), y_val)
        row = {"config": name, "seed": seed, "val_nasa_mean": val["nasa"] / len(y_val), "val_rmse": val["rmse"], "val_mae": val["mae"]}
        for ds in TEST_SETS:
            X_test, true = test_windows(scaler, features, seq_len, ds)
            pred = predict(X_test)
            official, capped = rul_metrics(pred, true), rul_metrics(pred, np.minimum(true, cap))
            row.update({f"{ds}_rmse": official["rmse"], f"{ds}_mae": official["mae"], f"{ds}_nasa": official["nasa"],
                        f"{ds}_bias": official["bias"], f"{ds}_rmse_capped": capped["rmse"]})
        rows.append(row)
    return rows


def main():
    config = load_config()
    data = prepare_data(config, config["system"]["seed"])
    rows = [r for seed in SEEDS for r in run_baselines(seed, config, data)]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS_DIR, "baselines.csv"), index=False)
    print(out.groupby("config")[["val_nasa_mean", "val_rmse"] + [f"{ds}_rmse" for ds in TEST_SETS]].mean().round(2))


if __name__ == "__main__":
    main()
