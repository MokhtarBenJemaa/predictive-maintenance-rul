"""
Score a trained checkpoint on the official CMAPSS holdout test set.

    python src/evaluate.py                   # dataset from config.yaml, models/best_model.pth
    python src/evaluate.py --dataset FD003

For each test engine, the model predicts RUL at its last recorded cycle; that prediction is
compared with the official answer in RUL_FD00X.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd

from preprocessing import DATA_DIR, load_cmapss_data
from inference import DEFAULT_SCALER_PATH, Predictor, load_deployed_predictor
from metrics import rul_metrics
from train import DEFAULT_CONFIG, load_config


def load_test_set(dataset, data_dir=DATA_DIR):
    """Raw test cycles and the official true RUL per engine (row i of RUL file = unit i+1)."""
    test_path = os.path.join(data_dir, f"test_{dataset}.txt")
    rul_path = os.path.join(data_dir, f"RUL_{dataset}.txt")
    if not os.path.exists(test_path) or not os.path.exists(rul_path):
        raise FileNotFoundError(f"{test_path} or {rul_path} is missing.")
    test_df = load_cmapss_data(test_path)
    true_rul = pd.read_csv(rul_path, header=None)[0].to_numpy(dtype=np.float64)
    return test_df, true_rul


def evaluate_predictor(predictor, dataset, rul_cap=125, data_dir=DATA_DIR):
    """Returns per-engine predictions, metrics vs the official truth, and metrics vs truth capped at rul_cap."""
    test_df, true_rul = load_test_set(dataset, data_dir)
    preds = predictor.predict_units(test_df)
    preds["true_rul"] = true_rul[preds["unit"].to_numpy() - 1]
    preds["error"] = preds["predicted_rul"] - preds["true_rul"]
    official = rul_metrics(preds["predicted_rul"], preds["true_rul"])
    capped = rul_metrics(preds["predicted_rul"], np.minimum(preds["true_rul"], rul_cap))
    return preds, official, capped


def main():
    parser = argparse.ArgumentParser(description="Evaluate the deployed model (or one checkpoint) on the CMAPSS holdout test set.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", help="FD001..FD004 (default: data.dataset_name in config)")
    parser.add_argument("--model", help="a single checkpoint (default: the deployed model, the ensemble when built)")
    parser.add_argument("--scaler", default=DEFAULT_SCALER_PATH, help="scaler of --model")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = args.dataset or config["data"]["dataset_name"]
    predictor = load_deployed_predictor(config) if args.model is None else Predictor(args.model, args.scaler, config=config)
    preds, official, capped = evaluate_predictor(predictor, dataset, config["data"]["rul_max_cap"])
    if hasattr(predictor, "describe"):
        d = predictor.describe()
        name = f"ensemble: {d['networks']} networks x {d['network_weight']} + gradient boosting x {d['gradient_boosting_weight']}"
    else:
        name = f"checkpoint {args.model or 'models/best_model.pth'}"

    print("\n===============================")
    print(f"=== TEST SET RESULTS {dataset} ===")
    print("===============================")
    print(f"Model:       {name}")
    print(f"Engines:     {official['n']}")
    print(f"NASA Score:  {official['nasa']:,.2f}")
    print(f"RMSE:        {official['rmse']:.3f}")
    print(f"MAE:         {official['mae']:.3f}")
    print(f"Bias:        {official['bias']:+.2f} cycles (negative = predicts failure early)")
    print(f"Within +/-10: {official['within_10_pct']:.0f}% of engines")
    print(f"RMSE (true RUL capped at {config['data']['rul_max_cap']}, as in many papers): {capped['rmse']:.3f}")
    if "rul_low" in preds:
        truth = preds["true_rul"]
        inside = ((truth >= preds["rul_low"]) & (truth <= preds["rul_high"])).mean()
        print(f"{predictor.interval_level:.0%} range: true RUL inside for {inside:.0%} of engines "
              f"({np.isinf(preds['rul_high']).mean():.0%} open-ended)")
    print("===============================\n")


if __name__ == "__main__":
    main()
