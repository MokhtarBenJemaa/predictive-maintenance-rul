"""
Non-deep-learning baselines, evaluated exactly like the neural models (same engine split, same
scaler, same test-like validation, same holdout test protocol). A deep model is only worth its
complexity if it beats these.

    python src/baselines.py      # appends rows to results/baselines.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from preprocessing import load_and_combine_datasets, add_rul, normalize_features, create_sequences
from inference import ROOT, build_window
from metrics import rul_metrics
from train import load_config, split_by_unit, make_test_like_windows
from evaluate import load_test_set

RESULTS_DIR = os.path.join(ROOT, "results")
SEEDS = [42, 43, 44]


def window_summary(X):
    """Per-sensor last value, mean and least-squares slope over the window: (N, T, F) -> (N, 3F)."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (X * t[None, :, None]).sum(axis=1) / (t ** 2).sum()
    return np.concatenate([X[:, -1, :], X.mean(axis=1), slope], axis=1)


def test_windows(scaler, features, seq_len, dataset):
    test_df, true_rul = load_test_set(dataset)
    scaled = scaler.transform(test_df[features])
    units = test_df["unit"].to_numpy()
    order = pd.unique(units)
    X = np.stack([build_window(scaled[units == u], seq_len) for u in order])
    return X, true_rul[order.astype(int) - 1]


def run_baselines(seed, config):
    data_cfg = config["data"]
    features, seq_len, cap = data_cfg["features"], data_cfg["sequence_length"], data_cfg["rul_max_cap"]
    df = add_rul(load_and_combine_datasets(data_cfg["dataset_name"], data_cfg.get("extra_datasets", []), verbose=False), cap)
    train_df, val_df = split_by_unit(df, 0.8, seed)
    train_df, val_df, scaler = normalize_features(train_df, val_df, features)
    X_train, y_train = create_sequences(train_df, seq_len, features)
    X_val, y_val = make_test_like_windows(val_df, seq_len, features, config["training"].get("val_cuts_per_engine", 10), seed)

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
        for ds in ("FD001", "FD003"):
            X_test, true = test_windows(scaler, features, seq_len, ds)
            pred = predict(X_test)
            official, capped = rul_metrics(pred, true), rul_metrics(pred, np.minimum(true, cap))
            row.update({f"{ds}_rmse": official["rmse"], f"{ds}_mae": official["mae"], f"{ds}_nasa": official["nasa"],
                        f"{ds}_bias": official["bias"], f"{ds}_rmse_capped": capped["rmse"]})
        rows.append(row)
    return rows


def main():
    config = load_config()
    rows = [r for seed in SEEDS for r in run_baselines(seed, config)]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS_DIR, "baselines.csv"), index=False)
    print(out.groupby("config")[["val_rmse", "FD001_rmse", "FD001_nasa", "FD003_rmse"]].mean().round(2))


if __name__ == "__main__":
    main()
